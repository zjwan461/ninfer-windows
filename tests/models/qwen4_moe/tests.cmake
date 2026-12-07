# Qwen4 text config is parsed from the artifact directory alone; no device or weights are needed.
ninfer_add_test(ninfer_qwen4_config_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_config.cpp"
  LIBRARIES ninfer_model_loading)

# PLE n-gram hashing is host-side integer arithmetic over the artifact's hash tables; the expected
# pool ids come from the reference implementation, so this pins the segmentation rule (eos reset,
# per-order multipliers, per-head vocabularies) without a device or the 20 B-row table.
ninfer_add_test(ninfer_qwen4_ple_hash_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ple_hash.cpp"
  LIBRARIES ninfer_model_runtime)

# Template contracts: the public reasoning-effort vocabulary projected onto the four rendered
# values, and the canonical member order of a tool definition.
ninfer_add_test(ninfer_qwen4_template_contract_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_template_contract.cpp"
  LIBRARIES ninfer_model_runtime)

# Per-sequence state that lives outside the StateImage: rewinding the PLE convolution history
# (channel-major) and the indexer's carried pool (column-major) to a resume frontier.
ninfer_add_test(ninfer_qwen4_persistent_state_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_persistent_state.cpp"
  LIBRARIES ninfer_model_runtime ninfer_core)
