"""The bundled sample: packaged, reproducible, and what `dsearch demo` indexes."""

from __future__ import annotations

import hashlib
import importlib.util
import re
import sys
from pathlib import Path

import pytest

from dsearch import sample
from dsearch.extract import extract

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "make_sample.py"

# MuPDF writes its own version into every file it saves, in a header comment and
# in the trailer. Those bytes change with each MuPDF release and say nothing
# about whether the script and the committed file still agree.
MUPDF_STAMP = re.compile(rb"MuPDF \d+(?:\.\d+)*")


def digest(path: Path) -> str:
    """Hash a PDF's bytes with MuPDF's version stamp blanked out."""
    return hashlib.sha256(MUPDF_STAMP.sub(b"MuPDF", path.read_bytes())).hexdigest()


class TestPackagedSample:
    def test_sample_ships_inside_the_package(self):
        path = sample.sample_path()
        assert path.is_file()
        assert path.name == sample.SAMPLE_FILENAME
        assert "dsearch" in path.parts

    def test_copy_sample_is_idempotent(self, tmp_path: Path):
        first = sample.copy_sample(tmp_path / "demo")
        stamp = first.stat().st_mtime_ns
        second = sample.copy_sample(tmp_path / "demo")
        assert second == first
        assert second.stat().st_mtime_ns == stamp  # not rewritten

    def test_extracts_like_a_real_book(self):
        pages = extract(sample.sample_path())
        assert len(pages) > 20
        # Front matter has no arabic folio; the first chapter opens on folio 1.
        assert pages[0].printed_page is None
        first_body = next(p for p in pages if p.printed_page == 1)
        assert first_body.chapter is not None
        assert first_body.chapter.startswith("I.")
        assert {p.chapter for p in pages if p.chapter} >= {
            "I. Of Our Spiritual Strivings",
            "II. Of the Dawn of Freedom",
            "III. Of Mr. Booker T. Washington and Others",
        }
        joined = "\n".join(p.text for p in pages)
        assert "problem of the Twentieth Century is the problem of the color" in joined
        assert "—" in joined  # typographic characters survive the typesetting
        assert "·" not in joined


@pytest.mark.skipif(not SCRIPT.is_file(), reason="scripts/ is not in the installed package")
class TestGenerator:
    def test_committed_pdf_matches_the_script(self, tmp_path: Path):
        """Regenerating the sample must give the committed bytes, or the two have drifted.

        The comparison leaves out MuPDF's version stamp, so a PyMuPDF upgrade
        that changes nothing else does not ask for the file to be regenerated.
        """
        spec = importlib.util.spec_from_file_location("make_sample", SCRIPT)
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module  # dataclasses resolve annotations through sys.modules
        spec.loader.exec_module(module)
        out = tmp_path / "sample.pdf"
        pages = module.build(module.DEFAULT_TEXT, out)
        assert pages == len(extract(out))
        assert digest(out) == digest(sample.sample_path()), (
            "run `uv run python scripts/make_sample.py` and commit"
        )

    def test_digest_ignores_only_the_mupdf_version(self, tmp_path: Path):
        old = tmp_path / "old.pdf"
        new = tmp_path / "new.pdf"
        changed = tmp_path / "changed.pdf"
        old.write_bytes(b"% Written by MuPDF 1.28.2\n<</Producer(MuPDF 1.28.2)>>\nbody")
        new.write_bytes(b"% Written by MuPDF 1.28.6\n<</Producer(MuPDF 1.28.6)>>\nbody")
        changed.write_bytes(b"% Written by MuPDF 1.28.2\n<</Producer(MuPDF 1.28.2)>>\nBody")
        assert digest(old) == digest(new)
        assert digest(old) != digest(changed)
