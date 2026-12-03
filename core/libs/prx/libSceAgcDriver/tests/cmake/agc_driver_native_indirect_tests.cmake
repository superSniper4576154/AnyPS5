if(BUILD_TESTING AND TARGET agc_driver_native_indirect_tests)
    add_test(NAME agc_driver_native_indirect_fallback COMMAND agc_driver_native_indirect_tests fallback)
    set_tests_properties(agc_driver_native_indirect_fallback PROPERTIES ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1" SKIP_RETURN_CODE 77 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    if(WIN32)
        set_tests_properties(agc_driver_native_indirect_fallback PROPERTIES ENVIRONMENT_MODIFICATION
                "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
    endif()
endif()
