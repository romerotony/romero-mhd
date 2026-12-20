/// \file Rayleigh–Taylor application callbacks and setup.

#ifndef PGEN_RT_HPP_
#define PGEN_RT_HPP_

namespace parthenon {
class ApplicationInput;
} // namespace parthenon

namespace rt {

/**
 * @brief Attach the problem generator, package callback, and wall conditions.
 *
 * @param app Parthenon application configuration to update before mesh creation.
 */
void Configure(parthenon::ApplicationInput &app);

} // namespace rt

#endif // PGEN_RT_HPP_
