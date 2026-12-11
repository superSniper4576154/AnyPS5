if(BUILD_TESTING)
    add_test(NAME agc_driver_bda_page_index_cpu COMMAND agc_driver_bda_page_index_tests --cpu)
    set_tests_properties(agc_driver_bda_page_index_cpu PROPERTIES TIMEOUT 120)
    if(WIN32)
        set_tests_properties(agc_driver_bda_page_index_cpu PROPERTIES ENVIRONMENT_MODIFICATION
            "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
    endif()
endif()
