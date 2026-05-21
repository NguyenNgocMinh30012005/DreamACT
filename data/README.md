# Data

The default scripts generate a small offline PushT-lite dataset on demand and
store it as `.npz`. These generated files are ignored by git.

To replace the toy data with a robotics dataset, adapt
`dreamact.data.build_chunk_arrays` to emit:

- `state`: current low-dimensional observation.
- `action_chunk`: future action chunk with shape `(H, action_dim)`.
- `next_state`: state after the chunk.
- `progress`: scalar task progress target.
- `risk`: scalar risk proxy.

