if(BUILD_TESTING)
    set_property(TEST agc_driver_compute_prebuild_demand APPEND PROPERTY ENVIRONMENT "APS5_PREBUILD_THREADS=4;APS5_PREBUILD_DURING_DEMAND=1")
    set_tests_properties(agc_driver_compute_prebuild_demand PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
endif()
