/// \file Registers the Sod shock tube.

#ifndef PGEN_SOD_HPP_
#define PGEN_SOD_HPP_

namespace parthenon {
class ApplicationInput;
}

namespace sod {
/**
 * @brief Register the Hydro package and the Sod initializer.
 *
 * @param app Parthenon application callbacks.
 */
void Configure(parthenon::ApplicationInput &app);
} // namespace sod

#endif // PGEN_SOD_HPP_
