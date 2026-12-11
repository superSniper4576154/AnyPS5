if(BUILD_TESTING)
    foreach(matrix formats bounds null type reserved vertex scalar)
        add_test(NAME agc_driver_buffer_descriptor_differential_${matrix} COMMAND agc_driver_buffer_descriptor_differential_tests ${matrix})
        set_tests_properties(agc_driver_buffer_descriptor_differential_${matrix} PROPERTIES
            ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1" SKIP_RETURN_CODE 77 TIMEOUT 600 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
        if(WIN32)
            set_tests_properties(agc_driver_buffer_descriptor_differential_${matrix} PROPERTIES ENVIRONMENT_MODIFICATION
                "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
        endif()
    endforeach()
endif()
