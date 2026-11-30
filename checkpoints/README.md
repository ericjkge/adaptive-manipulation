# Checkpoints for the final method

The final method needs three files:

| File | Where | md5 |
|---|---|---|
| LeWM world model `lewm.pt` | HF [`ericjkge/ogb-cube`](https://huggingface.co/ericjkge/ogb-cube) | — |
| Eric's image policy `policy_chunk5.pt` | HF `ericjkge/ogb-cube` | — |
| **Waypoint model trained on goals within 50 steps** | `waypoint_flow_g50.pt` (here) | 6b9954fcec7af65d10d1538bbb4d233a |

Also here (image-policy variants, brief section 5.6): `policy_chunk5_g50.pt` (ec744097…, goals within 50),
`policy_chunk5_mix50.pt` (d884229a…, mixed near/far goals), `policy_chunk5_g0control.pt` (fab6cc18…, retrained
goal-anywhere control). Eric's original waypoint model `waypoint_flow.pt` is on HF.

Latent-policy checkpoints are in [`../side_latent_policy/checkpoints/`](../side_latent_policy/checkpoints/) and are not
part of the final method.
