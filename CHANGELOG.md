## [0.8.13](https://github.com/ethan-010203/magpie-devin-cloud/compare/v0.8.12...v0.8.13) (2026-12-27)


### Bug Fixes

* isolate per-account credentials for Magpie multi-account routing and surface negative balances ([cdc458c](https://github.com/ethan-010203/magpie-devin-cloud/commit/cdc458c4949c830f4fac2db0890a364909bd7f59))

## [0.8.12](https://github.com/ethan-010203/magpie-devin-cloud/compare/v0.8.11...v0.8.12) (2026-12-25)


### Bug Fixes

* drop permanently inaccessible stale session IDs during bulkArchive and add Magpie Discover metadata ([61514f4](https://github.com/ethan-010203/magpie-devin-cloud/commit/61514f4bf1c80764631f0fa7811e2e80bf7b3206))

## [0.8.11](https://github.com/ethan-010203/magpie-devin-cloud/compare/v0.8.10...v0.8.11) (2026-12-25)


### Bug Fixes

* 修复会话锁死、会话泄漏与工具参数丢失 ([e0dca73](https://github.com/ethan-010203/magpie-devin-cloud/commit/e0dca7376129b744583e1abcb9f175b2dafb2f7a)), closes [#42](https://github.com/ethan-010203/magpie-devin-cloud/issues/42)

## [0.8.10](https://github.com/ethan-010203/magpie-devin-cloud/compare/v0.8.9...v0.8.10) (2026-12-25)


### Bug Fixes

* do not migrate pending archive IDs without a known workspace ([4dc1f80](https://github.com/ethan-010203/magpie-devin-cloud/commit/4dc1f8066e443f5681ee792098e600d4867ea560))
* isolate Devin session cache by workspace cwd ([07fe81f](https://github.com/ethan-010203/magpie-devin-cloud/commit/07fe81f8742280cb688862b1f3aee874144924f1))
* migrate same-workspace sessions from the pre-cwd cache ([7ecd7bb](https://github.com/ethan-010203/magpie-devin-cloud/commit/7ecd7bb76d321e3a5f465daa45cdbd5fad210897))

## [0.8.9](https://github.com/ethan-010203/magpie-devin-cloud/compare/v0.8.8...v0.8.9) (2026-12-25)


### Bug Fixes

* 保留省略 content 的 ACP 回放消息内容 ([1342921](https://github.com/ethan-010203/magpie-devin-cloud/commit/134292131437c752e904a3c3fe2e49bc4318dc1e))

## [0.8.8](https://github.com/ethan-010203/magpie-devin-cloud/compare/v0.8.7...v0.8.8) (2026-12-25)


### Bug Fixes

* add indexes to native MCP tool calls ([521f865](https://github.com/ethan-010203/magpie-devin-cloud/commit/521f8657a0f553ecd3194b111cd078e908b5e7db))

## [0.8.7](https://github.com/ethan-010203/magpie-devin-cloud/compare/v0.8.6...v0.8.7) (2026-12-25)


### Bug Fixes

* keep recovering when the socket drops again during session/resume ([f339537](https://github.com/ethan-010203/magpie-devin-cloud/commit/f339537aebca2908f76ee7a7a952fe895709c58f))
* 保留恢复阶段再次断流的 turn ([ca5ac6c](https://github.com/ethan-010203/magpie-devin-cloud/commit/ca5ac6c10c4c862535358f766efce3fa6c8be5af))

## [0.8.6](https://github.com/ethan-010203/magpie-devin-cloud/compare/v0.8.5...v0.8.6) (2026-12-25)


### Bug Fixes

* buffer early ACP output until the current turn is confirmed ([6e0917d](https://github.com/ethan-010203/magpie-devin-cloud/commit/6e0917d8b2db083057f68ab85364c39f95ca9813))
* preserve ACP updates received before prompt response ([ffd3ba0](https://github.com/ethan-010203/magpie-devin-cloud/commit/ffd3ba0fea1360134480be1ce3ceadded999757e))

## [0.8.5](https://github.com/ethan-010203/magpie-devin-cloud/compare/v0.8.4...v0.8.5) (2026-12-25)


### Bug Fixes

* preserve cwd when recycling Devin sessions ([e4712e7](https://github.com/ethan-010203/magpie-devin-cloud/commit/e4712e727b7f3af57b92c93339111f5bde47f7a6))

## [0.8.4](https://github.com/ethan-010203/magpie-devin-cloud/compare/v0.8.3...v0.8.4) (2026-12-25)


### Bug Fixes

* anchor replay recovery to the current prompt messageId ([284621f](https://github.com/ethan-010203/magpie-devin-cloud/commit/284621ff43aa44336fd2fafc56454502a7c986b2)), closes [#12](https://github.com/ethan-010203/magpie-devin-cloud/issues/12)

## [0.8.3](https://github.com/ethan-010203/magpie-devin-cloud/compare/v0.8.2...v0.8.3) (2026-12-25)


### Bug Fixes

* preserve POSIX ACP cwd on Windows ([ed68ae9](https://github.com/ethan-010203/magpie-devin-cloud/commit/ed68ae94984d1eb2ea35f0d44eada745285e65d7))
