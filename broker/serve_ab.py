"""Enable the selected sm86 kernels on the QEngine server's own worker thread."""
import os
import sys
sys.path.insert(0, os.environ["PYTHONPATH"])
from engine import Engine
from core.app import main

init = Engine.__init__


def initialize(self, *args, **kwargs):
    init(self, *args, **kwargs)
    if os.getenv('AB_ARM'):
        from sweep import config
        if self.lib.sm86_arm(config(os.environ['AB_ARM'], 1, 0)):
            raise RuntimeError("sm86 arm selection failed")
        print("sm86 arm enabled", flush=True)


Engine.__init__ = initialize
main()
