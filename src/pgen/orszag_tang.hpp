/// \file Registers the Orszag–Tang vortex.

#ifndef PGEN_ORSZAG_TANG_HPP_
#define PGEN_ORSZAG_TANG_HPP_

namespace parthenon {
class ApplicationInput;
}

namespace orszag_tang {
/**
 * @brief Register the Hydro package and the Orszag–Tang initializer.
 *
 * @param app Parthenon application callbacks.
 */
void Configure(parthenon::ApplicationInput &app);
} // namespace orszag_tang

#endif // PGEN_ORSZAG_TANG_HPP_
