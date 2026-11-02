/* hostthreads.h -- how the engine's host threads wait and how they are scheduled: the spin windows
 * of their hand-offs, their priorities and the CPU idle-latency request.
 *
 * Every setting is an environment variable read once (docs/GUIDE.md §8). All of them trade CPU,
 * power or other threads' latency for the step's and are off unless asked for:
 *
 *   RADIANCE_BARRIER_SPIN_US     the rank barrier's spin before it parks (default 0: parks at
 *                                once; N spins up to N us first)
 *   RADIANCE_RANK_PREWAKE_US     on a step not issued ahead, wake the parked rank threads when the
 *                                card goes idle and let them spin this long for the next release
 *   RADIANCE_WAIT_SPIN_US        the step loop's and the ranks' host waits poll the card's signal
 *                                this long at their start, before sleeping in the driver (AQL
 *                                only); it pays off only on a wait shorter than the window
 *   RADIANCE_ENGINE_NICE         the step loop and rank threads move N nice levels (negative
 *                                raises them and needs CAP_SYS_NICE; refused with a warning)
 *   RADIANCE_CPU_DMA_LATENCY_US  hold a PM QoS request of N us on /dev/cpu_dma_latency while the
 *                                engine runs, keeping cores out of idle states slower to leave
 *                                (needs write access to the device, root by default)
 */
#pragma once
#include <cstdint>
#include <string>

namespace rad {
namespace hostthreads {

/* RADIANCE_BARRIER_SPIN_US in ns; 0 (off) unless set. */
int64_t barrier_spin_ns();
/* RADIANCE_RANK_PREWAKE_US in ns; 0 (off) unless set. */
int64_t rank_prewake_ns();
/* The calling thread's host-wait poll budget in ns: RADIANCE_WAIT_SPIN_US on a thread that called
 * engine_thread(), else 0. */
int64_t wait_spin_ns();

/* First thing on the step loop's thread and on each rank thread: marks the thread's host waits as
 * the step's critical path (wait_spin_ns) and applies RADIANCE_ENGINE_NICE. */
void engine_thread();
/* RADIANCE_CPU_DMA_LATENCY_US: opens the request on the first call and holds it for the process's
 * life (the kernel drops it when the descriptor closes). Does nothing unless set. */
void hold_cpu_latency();

/* The variables above that are set, with their values, for the startup log; empty when none. */
std::string describe();

}  /* namespace hostthreads */
}  /* namespace rad */
