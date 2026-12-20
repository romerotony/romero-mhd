/// \file Registers the circularly polarized Alfvén wave.

#ifndef PGEN_CPAW_HPP_
#define PGEN_CPAW_HPP_

namespace parthenon {
class ApplicationInput;
}

namespace cpaw {
/**
 * @brief Register the Hydro package and the Alfvén wave initializer.
 *
 * @param app Parthenon application callbacks.
 */
void Configure(parthenon::ApplicationInput &app);
} // namespace cpaw

#endif // PGEN_CPAW_HPP_
