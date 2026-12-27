#!/usr/bin/env python3
"""Inspect and patch selected control fields in an sm_86 CUDA ELF cubin.

Run with pyelftools installed (build/asm-venv/bin/python tools/hardware/sass_control.py).
PCs are byte offsets from the beginning of the exact function symbol.
Marks follow arXiv:2611.24437, sections II-B and V-B. The three-bit field
can also encode operand reuse. Only zero fields on known opcode forms may
be marked. Verify SASS and test correctness on the target GPU.
"""

import argparse
import json
from pathlib import Path

from elftools.elf.elffile import ELFFile

STALL = 0xF << 105
YIELD = 1 << 109
MARK = 7 << 122
MARKS = {"start": 1, "tile": 2, "end": 4}

# Low 12-bit opcode forms observed in the local sm_86 SASS. Unknown forms
# are deliberately excluded. Arithmetic forms require the yield hint.
ARITHMETIC = {0x210, 0x810, 0xA10, 0x212, 0x812, 0xA12, 0x221, 0x223, 0x824, 0xA24}
OTHER = {0x919, 0x947, 0x981}  # S2R, BRA, LDG


def number(s):
    return int(s, 0)


def functions(path):
    result = {}
    with path.open("rb") as f:
        elf = ELFFile(f)
        # CUDA 13.3 emits ABI 8 with the architecture shifted by one byte.
        abi = elf.header["e_ident"]["EI_ABIVERSION"]
        arch = (elf.header["e_flags"] >> (8 if abi == 8 else 0)) & 0xff
        if (elf.header["e_machine"] != "EM_CUDA" or not elf.little_endian
                or elf.elfclass != 64 or arch != 86):
            raise ValueError("expected a little-endian ELF64 sm_86 CUDA cubin")
        symtab = elf.get_section_by_name(".symtab")
        if symtab is None:
            raise ValueError("cubin has no .symtab")
        for sym in symtab.iter_symbols():
            idx = sym["st_shndx"]
            if not isinstance(idx, int) or sym["st_info"]["type"] != "STT_FUNC":
                continue
            sec = elf.get_section(idx)
            if not sec.name.startswith(".text.") or not sec["sh_flags"] & 4:
                continue
            start = sym["st_value"] - sec["sh_addr"]
            size = sym["st_size"]
            if start < 0 or size <= 0 or start + size > sec["sh_size"]:
                raise ValueError(f"invalid function bounds: {sym.name}")
            offset = sec["sh_offset"] + start
            if offset % 16 or size % 16:
                raise ValueError(f"unaligned function: {sym.name}")
            if sym.name in result:
                raise ValueError(f"ambiguous function symbol: {sym.name}")
            result[sym.name] = (sec.name, offset, size)
    return result


def slot(data, function, pc):
    _, offset, size = function
    if pc < 0 or pc % 16 or pc + 16 > size:
        raise ValueError(f"PC {pc:#x} is outside or not aligned to a 16-byte slot")
    return int.from_bytes(data[offset + pc:offset + pc + 16], "little")


def fields(word):
    return dict(
        opcode=f"0x{word & 0xfff:03x}",
        stall=(word >> 105) & 15,
        yield_hint="off" if word & YIELD else "on",
        write_barrier=(word >> 110) & 7,
        read_barrier=(word >> 113) & 7,
        wait_mask=(word >> 116) & 63,
        bits_122_125=f"0x{(word >> 122) & 15:x}",
    )


def edit_slot(word, spec):
    pc_text, settings = spec.split(":", 1)
    pc = number(pc_text)
    changed_mask = 0
    mark = None
    for setting in settings.split(","):
        name, value = setting.split("=", 1)
        if name == "stall":
            mask, v = STALL, number(value)
            if not ((word >> 105) & 15) <= v <= 15:
                raise ValueError("stall must be 0..15 and cannot decrease")
            bits = v << 105
        elif name == "yield":
            mask = YIELD
            if value not in ("on", "off"):
                raise ValueError("yield must be on or off")
            bits = 0 if value == "on" else YIELD
            if bits != word & YIELD and word & MARK:
                raise ValueError("cannot change yield with an occupied mark/reuse field")
        elif name == "mark":
            mask = MARK
            if value not in MARKS:
                raise ValueError("mark must be start, tile or end")
            mark = value
            bits = word & MARK
        else:
            raise ValueError(f"unknown field: {name}")
        if changed_mask & mask:
            raise ValueError(f"duplicate field: {name}")
        changed_mask |= mask
        word = (word & ~mask) | bits
    if not changed_mask:
        raise ValueError("empty edit")
    if mark:
        opcode = word & 0xfff
        if word & (15 << 122):
            raise ValueError("mark/reuse field is occupied")
        if opcode not in OTHER and not (opcode in ARITHMETIC and not word & YIELD):
            raise ValueError("mark requires a known non-arithmetic opcode or arithmetic with yield on")
        word |= MARKS[mark] << 122
    return pc, word, changed_mask


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("list", help="list executable .text function symbols")
    listing.add_argument("cubin", type=Path)
    show = sub.add_parser("show", help="inspect slots in one exact function symbol")
    show.add_argument("cubin", type=Path)
    show.add_argument("symbol")
    show.add_argument("pc", type=number, nargs="*", help="byte offsets, e.g. 0x1c0; default all")
    patch = sub.add_parser("patch", help="write a new cubin with selected control changes")
    patch.add_argument("cubin", type=Path)
    patch.add_argument("output", type=Path)
    patch.add_argument("symbol")
    patch.add_argument("--edit", action="append", required=True, metavar="PC:FIELD=VALUE,...",
                       help="repeat per slot; fields are stall, yield and mark")
    args = parser.parse_args()

    try:
        syms = functions(args.cubin)
        if args.command == "list":
            for name, (section, offset, size) in sorted(syms.items()):
                print(json.dumps(dict(symbol=name, section=section, file_offset=hex(offset), size=size)))
            return
        if args.symbol not in syms:
            raise ValueError(f"no exact function symbol: {args.symbol}")
        fn = syms[args.symbol]
        original = args.cubin.read_bytes()
        if args.command == "show":
            for pc in args.pc or range(0, fn[2], 16):
                word = slot(original, fn, pc)
                print(json.dumps(dict(pc=hex(pc), raw=f"{word:032x}", **fields(word))))
            return

        data = bytearray(original)
        allowed = bytearray(len(data))
        seen = set()
        for spec in args.edit:
            pc = number(spec.split(":", 1)[0])
            if pc in seen:
                raise ValueError(f"duplicate PC {pc:#x}")
            seen.add(pc)
            before = slot(original, fn, pc)
            _, after, mask = edit_slot(before, spec)
            off = fn[1] + pc
            data[off:off + 16] = after.to_bytes(16, "little")
            allowed[off:off + 16] = mask.to_bytes(16, "little")
            print(json.dumps(dict(pc=hex(pc), raw_before=f"{before:032x}",
                                  raw_after=f"{after:032x}", xor=f"{before ^ after:032x}",
                                  before=fields(before), after=fields(after))))
        if any((a ^ b) & ~m for a, b, m in zip(original, data, allowed)):
            raise ValueError("verification failed: bits outside requested fields changed")
        if data == original:
            raise ValueError("no bits changed")
        with args.output.open("xb") as f:
            f.write(data)
        print(f"wrote {args.output}; verified only requested field bits changed")
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
