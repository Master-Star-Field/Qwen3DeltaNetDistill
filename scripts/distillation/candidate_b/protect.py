"""Build only the exclusion index on the CPU."""

from guard import prepare_refs
from records import DEFAULT

if __name__ == "__main__":
    prepare_refs(DEFAULT)
