# Qwen4 text config is parsed from the artifact directory alone; no device or weights are needed.
ninfer_add_test(ninfer_qwen4_config_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_config.cpp"
  LIBRARIES ninfer_model_loading)