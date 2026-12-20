COLOR_RESET=\033[0m
BOLD=\033[1m
BLUE_ARROW=\033[0;34m \033[0m

config ?= native

BUILD_DIR := $(if $(filter native, $(config)), build, build-$(config))

.PHONY: build

build:
	@echo "${BLUE_ARROW}${BOLD}Configuring Build Directory - Machine Config: $(config)${COLOR_RESET}"
	cmake -S . -B $(BUILD_DIR) -DMACHINE_CFG=cmake/$(config).cmake
	@echo "\n${BLUE_ARROW}${BOLD}Building romero-mhd${COLOR_RESET}"
	cmake --build $(BUILD_DIR) --parallel 8
	@echo "${BLUE_ARROW}${BOLD}romero-mhd Built${COLOR_RESET}"

clean:
	rm -rf build*
