/// \file Registers the Brio–Wu MHD shock tube.

#ifndef PGEN_BRIO_WU_HPP_
#define PGEN_BRIO_WU_HPP_

namespace parthenon {
class ApplicationInput;
}

namespace brio_wu {
/**
 * @brief Register the Hydro package and the Brio–Wu initializer.
 *
 * @param app Parthenon application callbacks.
 */
void Configure(parthenon::ApplicationInput &app);
} // namespace brio_wu

#endif // PGEN_BRIO_WU_HPP_
