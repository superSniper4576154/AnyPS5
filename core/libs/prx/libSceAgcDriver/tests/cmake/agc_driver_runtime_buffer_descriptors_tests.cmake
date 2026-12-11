if(BUILD_TESTING)
    add_test(NAME agc_driver_runtime_buffer_descriptors_enabled COMMAND agc_driver_runtime_buffer_descriptors_tests)
    set_tests_properties(agc_driver_runtime_buffer_descriptors_enabled PROPERTIES ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1;APS5_RUNTIME_BUFFER_DESCRIPTORS=1" SKIP_RETURN_CODE 77 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    add_test(NAME agc_driver_runtime_buffer_descriptors_synced COMMAND agc_driver_runtime_buffer_descriptors_tests)
    set_tests_properties(agc_driver_runtime_buffer_descriptors_synced PROPERTIES ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1;APS5_RUNTIME_BUFFER_DESCRIPTORS=synced" SKIP_RETURN_CODE 77 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    add_test(NAME agc_driver_runtime_buffer_descriptors_synced_cap COMMAND agc_driver_runtime_buffer_descriptors_tests)
    set_tests_properties(agc_driver_runtime_buffer_descriptors_synced_cap PROPERTIES ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1;APS5_RUNTIME_BUFFER_DESCRIPTORS=synced;APS5_RUNTIME_BUFFER_SYNCED_MAX_DWORDS=8" SKIP_RETURN_CODE 77 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    add_test(NAME agc_driver_runtime_buffer_descriptors_synced_fixed COMMAND agc_driver_runtime_buffer_descriptors_tests)
    set_tests_properties(agc_driver_runtime_buffer_descriptors_synced_fixed PROPERTIES ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1;APS5_RUNTIME_BUFFER_DESCRIPTORS=synced;APS5_RUNTIME_BUFFER_SYNCED_PROGRAMS=1064adf000,20" SKIP_RETURN_CODE 77 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    if(WIN32)
        set_tests_properties(agc_driver_runtime_buffer_descriptors_synced_fixed PROPERTIES ENVIRONMENT_MODIFICATION
            "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
        set_tests_properties(agc_driver_runtime_buffer_descriptors_synced_cap PROPERTIES ENVIRONMENT_MODIFICATION
            "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
        set_tests_properties(agc_driver_runtime_buffer_descriptors_synced PROPERTIES ENVIRONMENT_MODIFICATION
            "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
        set_tests_properties(agc_driver_runtime_buffer_descriptors_enabled PROPERTIES ENVIRONMENT_MODIFICATION
            "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
    endif()
endif()
