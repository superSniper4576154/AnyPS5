add_test(NAME agc_driver_generic_compute_identical_spirv COMMAND agc_driver_generic_compute_tests --identical-spirv)
set_tests_properties(agc_driver_generic_compute_identical_spirv PROPERTIES ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1" SKIP_RETURN_CODE 77 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
if(WIN32)
    set_tests_properties(agc_driver_generic_compute_identical_spirv PROPERTIES ENVIRONMENT_MODIFICATION
        "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
endif()
add_test(NAME agc_driver_generic_compute_matches_specialized COMMAND agc_driver_generic_compute_tests --matches-specialized)
set_tests_properties(agc_driver_generic_compute_matches_specialized PROPERTIES ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1" SKIP_RETURN_CODE 77 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
if(WIN32)
    set_tests_properties(agc_driver_generic_compute_matches_specialized PROPERTIES ENVIRONMENT_MODIFICATION
        "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
endif()
add_test(NAME agc_driver_generic_compute_sampling COMMAND agc_driver_generic_compute_tests --sampling)
set_tests_properties(agc_driver_generic_compute_sampling PROPERTIES ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1" SKIP_RETURN_CODE 77 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
if(WIN32)
    set_tests_properties(agc_driver_generic_compute_sampling PROPERTIES ENVIRONMENT_MODIFICATION
        "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
endif()
add_test(NAME agc_driver_generic_compute_split COMMAND agc_driver_generic_compute_tests --split)
set_tests_properties(agc_driver_generic_compute_split PROPERTIES ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1;APS5_GENERIC_COMPUTE=1;APS5_GENERIC_COMPUTE_SPLIT=1:0" SKIP_RETURN_CODE 77 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
if(WIN32)
    set_tests_properties(agc_driver_generic_compute_split PROPERTIES ENVIRONMENT_MODIFICATION
        "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
endif()
