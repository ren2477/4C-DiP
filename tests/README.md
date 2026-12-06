# Geometry and software checks

Run `python -m pytest -q` from the repository root after installing `.[test]`.
The tests cover stencil conventions, affine and inverted fields, four-color
separation, a known local projection, saved-field certification and the portable
repair interface. Synthetic test inputs contain no medical images.
