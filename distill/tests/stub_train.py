"""`python -m distill.tests.stub_train <distill.train args>`: the real distill.train CLI with the stub teacher (no FastReID checkpoint), for the sweep test."""
import sys
from unittest import mock

from distill import train
from distill.tests.helpers import StubTeacher

if __name__ == "__main__":
    with mock.patch.object(train, "build_teacher", lambda *a, **k: StubTeacher()):
        train.main(sys.argv[1:])
