# WebAssembly のビルド（docs/WASM.md）。emcmake cmake のときだけ読まれる。
set(CC_EXPORTS
  cc_last_error cc_fingerprint cc_observation_version cc_rules_version cc_num_rot cc_type_count cc_slot_of_piece cc_piece_of_slot
  cc_out_u32 cc_out_i32
  cc_game_new cc_game_copy cc_game_from_snapshot cc_state_size cc_game_free cc_game_draw cc_game_legal cc_game_apply cc_game_apply_trusted cc_game_info cc_game_winner cc_game_tiles cc_game_meeples
  cc_batch_new cc_batch_free cc_batch_layout cc_batch_postprocess cc_encode
  cc_session_new cc_session_free cc_session_batch cc_session_set_root cc_session_all_done cc_session_collect
  cc_session_apply cc_session_apply_logits cc_session_finished cc_session_root cc_session_root_layout
  cc_session_root_value cc_session_root_raw_value cc_session_simulations cc_session_best_move
  cc_solve cc_solve_result malloc free)
list(TRANSFORM CC_EXPORTS PREPEND "_")
list(JOIN CC_EXPORTS "," CC_EXPORTS)

add_executable(ccarcassonne_core ccarcassonne_wasm.cpp)
target_link_libraries(ccarcassonne_core PRIVATE ccarcassonne)
target_compile_options(ccarcassonne_core PRIVATE -fwasm-exceptions)
set_target_properties(ccarcassonne_core PROPERTIES SUFFIX ".mjs" RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
target_link_options(ccarcassonne_core PRIVATE
  -O3 -fwasm-exceptions
  -sMODULARIZE=1 -sEXPORT_ES6=1 -sEXPORT_NAME=createCcarcassonneCore
  -sALLOW_MEMORY_GROWTH=1 -sFILESYSTEM=0 -sENVIRONMENT=web,worker,node
  "-sEXPORTED_FUNCTIONS=${CC_EXPORTS}"
  -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAP32,HEAPU32,HEAPF32,HEAPF64,UTF8ToString)

# 包みと変換は写して、成果物の4つを同じ場所に置く（毎回の build で写す）。
add_custom_target(ccarcassonne_js ALL
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${CMAKE_CURRENT_SOURCE_DIR}/ccarcassonne.mjs
          ${CMAKE_CURRENT_SOURCE_DIR}/research.mjs ${CMAKE_BINARY_DIR})
