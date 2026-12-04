if(BUILD_TESTING)
    add_test(NAME agc_driver_implied_writes_in_place_on COMMAND agc_driver_implied_writes_in_place_tests)
    set_tests_properties(agc_driver_implied_writes_in_place_on PROPERTIES
        ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1;APS5_IMPLIED_WRITES_IN_PLACE=1;APS5_VERIFY_IMPLIED_WRITES_IN_PLACE=1"
        SKIP_RETURN_CODE 77 TIMEOUT 30 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    add_test(NAME agc_driver_implied_writes_in_place_minimum COMMAND agc_driver_implied_writes_in_place_tests)
    set_tests_properties(agc_driver_implied_writes_in_place_minimum PROPERTIES
        ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1;APS5_IMPLIED_WRITES_IN_PLACE=128"
        SKIP_RETURN_CODE 77 TIMEOUT 30 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    add_test(NAME agc_bda_staging_implied_in_place COMMAND agc_driver_recorder_tests --bda-staging-only)
    set_tests_properties(agc_bda_staging_implied_in_place PROPERTIES
        ENVIRONMENT "APS5_IMPLIED_WRITES_IN_PLACE=1" SKIP_RETURN_CODE 77 TIMEOUT 30)
    if(WIN32)
        set_tests_properties(agc_driver_implied_writes_in_place_on agc_driver_implied_writes_in_place_minimum agc_bda_staging_implied_in_place PROPERTIES ENVIRONMENT_MODIFICATION
            "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
    endif()
endif()
