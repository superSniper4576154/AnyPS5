add_test(NAME agc_driver_generic_programs_generic COMMAND agc_driver_generic_programs_tests)
set_tests_properties(agc_driver_generic_programs_generic PROPERTIES ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1;APS5_GENERIC_COMPUTE=1;APS5_NO_PIPELINE_JOURNAL=1" TIMEOUT 120 SKIP_RETURN_CODE 77 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
add_test(NAME agc_driver_generic_programs_stable_keys COMMAND agc_driver_generic_programs_tests)
set_tests_properties(agc_driver_generic_programs_stable_keys PROPERTIES ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1;APS5_COMPUTE_AHEAD_STABLE_KEYS=1;APS5_NO_PIPELINE_JOURNAL=1" TIMEOUT 120 SKIP_RETURN_CODE 77 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
if(WIN32)
    set_tests_properties(agc_driver_generic_programs_generic agc_driver_generic_programs_stable_keys PROPERTIES ENVIRONMENT_MODIFICATION
        "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
endif()
