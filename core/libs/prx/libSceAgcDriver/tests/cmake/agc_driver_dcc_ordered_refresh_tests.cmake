if(TARGET agc_driver_dcc_ordered_refresh_tests)
    add_test(NAME agc_driver_dcc_ordered_refresh_on COMMAND agc_driver_dcc_ordered_refresh_tests)
    set_tests_properties(agc_driver_dcc_ordered_refresh_on PROPERTIES ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1;APS5_DCC_REFRESH_GPU_ORDERED=1;APS5_TRACE_FLUSH=1" SKIP_RETURN_CODE 77 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    if(WIN32)
        set_tests_properties(agc_driver_dcc_ordered_refresh_on PROPERTIES ENVIRONMENT_MODIFICATION
            "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
    endif()
endif()
