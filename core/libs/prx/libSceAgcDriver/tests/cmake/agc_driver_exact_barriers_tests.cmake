if(BUILD_TESTING)
    agc_add_draw_pipeline_test(agc_driver_exact_barriers)
    add_test(NAME agc_driver_exact_barriers_counted COMMAND agc_driver_exact_barriers_tests --counted)
    set_tests_properties(agc_driver_exact_barriers_counted PROPERTIES
        ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1;APS5_PROFILE_DRAW=1" SKIP_RETURN_CODE 77 TIMEOUT 60 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    add_test(NAME agc_driver_exact_barriers_uncounted COMMAND agc_driver_exact_barriers_tests --counted)
    set_tests_properties(agc_driver_exact_barriers_uncounted PROPERTIES
        ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1" SKIP_RETURN_CODE 77 TIMEOUT 60 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    set_property(TEST agc_driver_exact_barriers_uncounted APPEND PROPERTY ENVIRONMENT_MODIFICATION "APS5_PROFILE_DRAW=unset:" "APS5_PROFILE_GPU=unset:")
    add_test(NAME agc_driver_exact_barriers_trust_ring_order COMMAND agc_driver_exact_barriers_tests --trust)
    set_tests_properties(agc_driver_exact_barriers_trust_ring_order PROPERTIES
        ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1;APS5_TRUST_RING_ORDER=1" SKIP_RETURN_CODE 77 TIMEOUT 60 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    if(WIN32)
        set_property(TEST agc_driver_exact_barriers_counted agc_driver_exact_barriers_uncounted agc_driver_exact_barriers_trust_ring_order APPEND PROPERTY ENVIRONMENT_MODIFICATION
            "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
    endif()
endif()
