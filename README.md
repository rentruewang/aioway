<div align="center">
<img src="./assets/aioway-noto-sans.svg" />
</div>

[![Unit Testing](https://github.com/rentruewang/aioway/actions/workflows/unit-test.yaml/badge.svg)](https://github.com/rentruewang/aioway/actions/workflows/unit-test.yaml)
[![Pre Commit Checks](https://github.com/rentruewang/aioway/actions/workflows/pre-commit.yaml/badge.svg)](https://github.com/rentruewang/aioway/actions/workflows/pre-commit.yaml)
[![Publish](https://github.com/rentruewang/aioway/actions/workflows/publish.yaml/badge.svg)](https://github.com/rentruewang/aioway/actions/workflows/publish.yaml)
![PyPI](https://img.shields.io/pypi/v/aioway)
![Apache](https://img.shields.io/badge/license-Apache%202-blue)

# 🛣️ AioWay

> Development: [![](https://dcbadge.limes.pink/api/server/CEsuw3TRN)](https://discord.gg/CEsuw3TRN)

> AI on the way,
> build transparent deep learning pipelines with an optimizing compiler approach.

## 🥅 Our goal

- 🎁 Make deep learning transparent and controllable (white box).
- 🕵️ Cheap & fast & scalable analysis to augment agents amongst other tools.
- 🌉 Works across all architectures in deep learning.

## [🌟 Give us a star][star]!

That's all for now!

If you have read this far, please consider giving me a [star (⭐)][star] or a fork (🍴).

This will keep me motivated!

Or if you have too much cash at hand: [![BuyMeACoffee](https://raw.githubusercontent.com/pachadotdev/buymeacoffee-badges/main/bmc-yellow.svg)](https://www.buymeacoffee.com/rentruewang)

### 🗺️ Roadmap

I'm working on building features on the [alpha version](https://github.com/users/rentruewang/projects/16).

## 🤝 Contributing

Contributing is of course welcome. Please see the [contributing guide](./CONTRIBUTING.md) and follow the [code of conduct](./CODE_OF_CONDUCT.md).

## 👨‍👨‍👦‍👦 Contributors

<a href="https://github.com/rentruewang/aioway/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=rentruewang/aioway" />
</a>

## 🐨 Relation to koila

Aioway builds on top of the original [`koila` (moved to a branch)][koila]. The `torch` team built `FakeTensor` which overlaps a lot with `koila`'s functionality, so it's no longer maintained. See the rationale in the [koila][koila] branch.

Conceptually, `aioway` works in a similar way, but instead of `Tensor` ops, `aioway` focuses on a higher level, on **algorithm building**.

[koila]: https://github.com/rentruewang/aioway/tree/koila
[star]: https://github.com/rentruewang/aioway/stargazers
