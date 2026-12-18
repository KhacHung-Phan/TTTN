/*
* This file is part of Cleanflight.
*/

#include <stdbool.h>
#include <platform.h>
#include "drivers/bus.h"
#include "drivers/io.h"
#include "drivers/pwm_mapping.h"
#include "drivers/timer.h"

#ifdef USE_PINIOBOX
#include "io/piniobox.h"
#endif

timerHardware_t timerHardware[] = {
    // Motor outputs from schematic:
    // PB4 -> BLDC-1
    // PB5 -> BLDC-2
    // PB6 -> BLDC-3
    // PB7 -> BLDC-4

    DEF_TIM(TIM3, CH1, PB4, TIM_USE_OUTPUT_AUTO, 0, 0), // M1 / BLDC-1
    DEF_TIM(TIM3, CH2, PB5, TIM_USE_OUTPUT_AUTO, 0, 0), // M2 / BLDC-2
    DEF_TIM(TIM4, CH1, PB6, TIM_USE_OUTPUT_AUTO, 0, 0), // M3 / BLDC-3
    DEF_TIM(TIM4, CH2, PB7, TIM_USE_OUTPUT_AUTO, 0, 0), // M4 / BLDC-4

    // SoftSerial disabled for initial bring-up.
    // PA2 is UART2_TX.
    // PB9 is I2C1_SDA.
};

const int timerHardwareCount = sizeof(timerHardware) / sizeof(timerHardware[0]);