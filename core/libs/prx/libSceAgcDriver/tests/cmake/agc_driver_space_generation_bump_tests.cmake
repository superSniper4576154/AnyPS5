if(BUILD_TESTING)
    add_test(NAME agc_driver_space_generation_bump COMMAND agc_driver_graphics_tests)
    set_tests_properties(agc_driver_space_generation_bump PROPERTIES
        ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1;APS5_SPACE_GENERATION_BUMP=1;APS5_SPACE_TRIM_LEASE=1"
        SKIP_RETURN_CODE 77 TIMEOUT 300 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    if(WIN32)
        set_tests_properties(agc_driver_space_generation_bump PROPERTIES ENVIRONMENT_MODIFICATION
            "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
    endif()
endif()
