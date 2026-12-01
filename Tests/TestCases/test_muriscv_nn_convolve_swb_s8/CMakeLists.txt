if(SIMULATOR STREQUAL "PicoNut")
    # The large case uses .bss for two 80x80x64 images, a guard byte,
    # 64 3x3x64 filters and one int32 scratch entry per output element.
    math(EXPR swb_fixture_bytes "80 * 80 * 64 * (1 + 1 + 4) + 1 + 64 * 3 * 3 * 64")
    math(EXPR swb_test_min_ram "${swb_fixture_bytes} + ${PN_CFG_SYS_HEAP_SIZE} + ${PN_CFG_SYS_STACK_SIZE} + 0x10000")
    if(PN_CFG_SYS_RAM_SIZE LESS swb_test_min_ram)
        set(PN_CFG_SYS_RAM_SIZE ${swb_test_min_ram})
    endif()
endif()

add_muriscv_nn_unit_test(test_muriscv_nn_convolve_swb_s8)
