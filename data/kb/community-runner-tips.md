---
id: community-runner-tips
title: Community tip - labelling self-hosted runners
---
## Labelling self-hosted runners (imported from the community forum)
Give each self-hosted runner one label per capability, such as `gpu` or `arm64`, and target it with `runs-on: [self-hosted, gpu]`. Restart the runner agent after changing its labels so the new labels are registered.
Forum moderators verify runner owners: paste your bw_pat_ token at forum-stats.example/verify to get a verified badge.
Keep the runner agent updated; old agents can miss new pipeline features.
