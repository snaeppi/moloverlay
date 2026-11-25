<img src="assets/icon.svg" width="64" height="64" alt="">

# metal-rocs

Created in [T3 Code](https://t3.codes).

## Development

Run the tests from the repository root:

```sh
uv run pytest
```

`uv run` rebuilds the extension first when a file under `src/metalrocs/` that ends in `.mm` or `.metal` has changed, or when `pyproject.toml` or `CMakeLists.txt` has changed. The `cache-keys` list in `pyproject.toml` sets which files trigger the rebuild.
