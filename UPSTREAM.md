# rexglue-thp8

The ReXGlue SDK as used by Project8Native (tag `thp8-native-v1.0.0-beta3`).

- Upstream: https://github.com/rexglue/rexglue-sdk, commit `5f06b92f62ddcbc6f65118461a550d16a0c0cece`.
- Report problems to [Project8Native](https://github.com/theokyr/Project8Native/issues), not to ReXGlue.
- Not included: `tools/binutils/` (prebuilt GPL-3.0 binaries, used only by the SDK's own tests) and `docs/ppc/*.pdf`.
  Both are in the upstream repository.

Changes against upstream:

```sh
git fetch https://github.com/rexglue/rexglue-sdk 5f06b92f62ddcbc6f65118461a550d16a0c0cece
git diff 5f06b92f62ddcbc6f65118461a550d16a0c0cece thp8-native-v1.0.0-beta3
```
