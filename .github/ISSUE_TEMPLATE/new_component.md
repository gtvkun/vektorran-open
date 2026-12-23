---
name: New component
about: "Propose (or announce a PR with) a new scheduler, channel, traffic, mobility, ... model / PT-BR: proponha um componente novo"
title: "[component] <kind>/<name>"
labels: component
---

<!-- You can write in English or Brazilian Portuguese. / PT-BR: Você pode escrever em inglês ou em português do Brasil. -->

**Kind and name**
`kind`: (deployment, mobility, los, pathloss, shadowing, fading, antenna, precoder, csi, link_abstraction,
link_adaptation, harq, scheduler, traffic, association, handover, metric, observation, action, reward)
`name`:
Closest existing component (`--from`):

**Model**
Equations, parameters (default, range, unit).

**References (required)**
Document, version, section / equation / table. VektorRAN is clean-room: implementations come from standards
and papers only — never from code of simulators with restrictive licenses (see CONTRIBUTING.md).

**Validation**
How can it be checked? (reference values, figure of a paper, limiting cases such as "w = 0 gives PF")

- [ ] I will distribute it as a separate plugin package (entry points)
- [ ] I propose it for the core catalog
