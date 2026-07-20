from dataclasses import asdict, replace

import jax.numpy as jnp

import blackjax
from blackjax.adaptation import parismc_workflow
from blackjax.base import AdaptationAlgorithm
from tests.fixtures import BlackJAXTest


def _logdensity(position):
    in_cube = jnp.all((position >= 0.0) & (position <= 1.0))
    value = -0.5 * jnp.sum(((position - 0.5) / 0.2) ** 2)
    return jnp.where(in_cube, value, -jnp.inf)


def _bimodal_logdensity(position):
    left = -0.5 * jnp.sum(((position - 0.25) / 0.06) ** 2)
    right = -0.5 * jnp.sum(((position - 0.75) / 0.06) ** 2)
    return jnp.logaddexp(left, right)


def _small_config():
    return parismc_workflow.ParisMCWorkflowConfig(
        n_seed=4,
        max_iterations=3,
        gamma=2,
        alpha=4,
        trail_size=16,
        lhs_num=32,
        convergence_warmup=1,
        convergence_patience=1,
        tempered=parismc_workflow.TemperedInitializationConfig(
            num_particles=16,
            num_mcmc_steps=1,
            num_integration_steps=2,
            max_tempering_steps=2,
        ),
        finalizer=parismc_workflow.RelaxedDefensiveISConfig(
            num_importance_samples=64,
            num_mcmc_chains=8,
            num_mcmc_steps=2,
        ),
    )


class TestParisMCWorkflow(BlackJAXTest):
    def test_api_is_discoverable(self):
        config = parismc_workflow.default_config(20)
        self.assertEqual(config.trail_size, 3333)
        self.assertEqual(parismc_workflow.default_config(2).max_iterations, 2_000)
        self.assertEqual(asdict(config)["tempered"]["num_particles"], 2_560)
        self.assertIsNone(config.finalizer.num_importance_samples)
        self.assertIsNone(config.finalizer.num_mcmc_chains)
        self.assertEqual(config.finalizer.num_mcmc_steps, 10)
        self.assertTrue(config.finalizer.adaptive_full_covariance_is)
        self.assertFalse(config.finalizer.use_local_laplace_covariances)
        self.assertEqual(config.tempered.seed_selection_strategy, "standardized_farthest")
        self.assertEqual(config.tempered.seed_quality_quantile, 0.10)
        self.assertIsNone(config.tempered.local_covariance_neighbours)
        self.assertEqual(config.tempered.local_covariance_shrinkage, 0.20)
        self.assertEqual(config.merge_strategy, "js")
        self.assertTrue(config.reseed_enabled)
        self.assertTrue(config.low_ess_handoff_enabled)
        self.assertFalse(parismc_workflow.default_config(10).low_ess_handoff_enabled)
        self.assertIs(blackjax.parismc.trd_config, parismc_workflow.trd_config)

    def test_explicit_configuration_types_are_on_public_api(self):
        config = blackjax.parismc.TRDConfig(
            tempered=blackjax.parismc.TRDTemperedConfig(),
            finalizer=blackjax.parismc.TRDFinalizerConfig(),
        )

        self.assertIsInstance(config, parismc_workflow.ParisMCWorkflowConfig)

    def test_public_trd_budget_is_strict_and_dimension_scaled(self):
        budget = blackjax.parismc.trd_budget(
            75_000,
            20,
            importance_evaluations_per_draw=3,
        )
        self.assertEqual(budget.num_mcmc_steps, 240)
        self.assertLess(budget.target_evaluations, 75_000)
        self.assertEqual(
            budget.target_evaluations,
            3 * budget.num_importance_samples
            + budget.num_mcmc_chains * budget.num_mcmc_steps,
        )

    def test_density_diverse_tempered_seeds_retain_separated_regions(self):
        particles = jnp.array([[0.10, 0.10], [0.11, 0.10], [0.12, 0.11], [0.80, 0.80]])
        logdensities = jnp.array([4.0, 3.0, 2.0, 1.0])

        indices = parismc_workflow._density_diverse_seed_indices(
            particles, logdensities, n_seed=2, radius=0.15
        )

        self.assertEqual(set(map(int, indices)), {0, 3})

    def test_standardized_farthest_tempered_seeds_use_local_covariances(self):
        config = replace(
            _small_config().tempered,
            seed_selection_strategy="standardized_farthest",
            seed_quality_quantile=0.0,
            local_covariance_neighbours=4,
        )
        result = parismc_workflow.tempered_initialization(
            self.next_key(), _bimodal_logdensity, 2, 4, config
        )

        self.assertEqual(result.seed_covariances.shape, (4, 2, 2))
        self.assertFalse(
            bool(jnp.allclose(result.seed_covariances[0], result.seed_covariances[1]))
        )

    def test_configuration_validation(self):
        config = _small_config()
        invalid = parismc_workflow.ParisMCWorkflowConfig(
            n_seed=17, tempered=config.tempered
        )
        with self.assertRaisesRegex(ValueError, "at least n_seed"):
            blackjax.parismc.trd(_logdensity, 2, config=invalid)

        for field, value, message in (
            ("merge_warmup_steps", -1, "must be non-negative"),
            ("merge_interval", 0, "must be positive"),
            ("evidence_fraction", 0.0, "must be in"),
            ("low_ess_handoff_start", 0, "must be positive"),
            ("low_ess_handoff_max_fraction", 0.0, "must be in"),
            ("low_ess_handoff_patience", 0, "must be positive"),
            ("low_ess_handoff_check_interval", 0, "must be positive"),
        ):
            values = asdict(config)
            values["tempered"] = config.tempered
            values["finalizer"] = config.finalizer
            values[field] = value
            invalid = parismc_workflow.ParisMCWorkflowConfig(**values)
            with self.assertRaisesRegex(ValueError, message):
                blackjax.parismc.trd(_logdensity, 2, config=invalid)

        invalid = replace(
            config,
            finalizer=replace(config.finalizer, global_proposal_weight=1.0),
        )
        with self.assertRaisesRegex(ValueError, "global_proposal_weight"):
            blackjax.parismc.trd(_logdensity, 2, config=invalid)

        for field, value, message in (
            ("component_weight_exponent", -1.0, "must be non-negative"),
            ("local_covariance_inflation", 0.0, "must be positive"),
            ("local_covariance_jitter", -1.0, "must be non-negative"),
            ("num_importance_samples", 0, "must be positive or None"),
            ("num_mcmc_chains", 0, "must be positive or None"),
            ("num_mcmc_steps", 0, "must be positive"),
        ):
            invalid = replace(
                config,
                finalizer=replace(config.finalizer, **{field: value}),
            )
            with self.assertRaisesRegex(ValueError, message):
                blackjax.parismc.trd(_logdensity, 2, config=invalid)

    def test_end_to_end(self):
        algorithm = blackjax.parismc.trd(_logdensity, 2, config=_small_config())
        self.assertIsInstance(algorithm, AdaptationAlgorithm)
        result = algorithm.run(self.next_key(), jnp.full((2,), 0.5))

        self.assertIsInstance(result, parismc_workflow.ParisMCWorkflowResult)
        self.assertGreater(result.samples.shape[0], 8)
        self.assertLessEqual(result.samples.shape[0], 72)
        self.assertEqual(result.weights.shape, (result.samples.shape[0],))
        self.assertTrue(jnp.all(jnp.isfinite(result.samples)))
        self.assertTrue(jnp.all((result.samples >= 0.0) & (result.samples <= 1.0)))
        self.assertTrue(jnp.isfinite(result.info.log_evidence))
        self.assertGreater(result.info.target_evaluations, 0)
        self.assertEqual(
            int(result.info.target_evaluations),
            int(result.info.tempered_target_evaluations)
            + int(result.info.parismc_target_evaluations)
            + int(result.info.finalizer_target_evaluations),
        )
        self.assertGreaterEqual(result.info.mcmc_acceptance_rate, 0.0)
        self.assertLessEqual(result.info.mcmc_acceptance_rate, 1.0)
        self.assertEqual(
            result.parismc_state.merge_warmup_steps,
            _small_config().merge_warmup_steps,
        )
        self.assertEqual(
            result.parismc_state.merge_interval,
            _small_config().merge_interval,
        )

    def test_finalizer_sample_counts_scale_with_parismc_evaluations(self):
        config = _small_config()
        config = replace(
            config,
            finalizer=replace(
                config.finalizer,
                num_importance_samples=None,
                num_mcmc_chains=None,
            ),
        )
        result = blackjax.parismc.trd(_logdensity, 2, config=config).run(
            self.next_key(), jnp.full((2,), 0.5)
        )

        parismc_evaluations = int(result.parismc_state.total_evals)
        alive_count = int(jnp.sum(result.parismc_state.alive))
        tempered_evaluations = config.tempered.num_particles * (
            1
            + int(result.info.tempering_steps)
            * (
                3
                + config.tempered.num_mcmc_steps * config.tempered.num_integration_steps
            )
        )
        exploration_evaluations = tempered_evaluations + parismc_evaluations
        overhead = 1
        if exploration_evaluations > alive_count + 3:
            overhead += alive_count
        budget = blackjax.parismc.trd_budget(
            exploration_evaluations,
            2,
            requested_mcmc_steps=config.finalizer.num_mcmc_steps,
            overhead_evaluations=overhead,
        )
        self.assertGreater(result.samples.shape[0], budget.num_mcmc_chains)
        self.assertLessEqual(
            result.samples.shape[0],
            budget.num_importance_samples + budget.num_mcmc_chains,
        )
        self.assertEqual(
            int(result.info.target_evaluations)
            - tempered_evaluations
            - parismc_evaluations,
            budget.target_evaluations,
        )
        self.assertLess(budget.target_evaluations, exploration_evaluations)

    def test_fractional_finalizer_budget_is_batched_and_bounded(self):
        config = replace(
            _small_config(),
            finalizer=replace(
                _small_config().finalizer,
                num_importance_samples=None,
                num_mcmc_chains=None,
                importance_sample_fraction=0.10,
                mcmc_evaluation_fraction=0.50,
                max_mcmc_chains=5,
                evaluation_batch_size=3,
            ),
        )
        result = blackjax.parismc.trd(_logdensity, 2, config=config).run(
            self.next_key(), jnp.full((2,), 0.5)
        )

        exploration = int(result.info.tempered_target_evaluations) + int(
            result.info.parismc_target_evaluations
        )
        self.assertLess(int(result.info.finalizer_target_evaluations), exploration)

    def test_adaptive_full_covariance_budget_uses_ess_weighted_groups(self):
        config = replace(
            _small_config(),
            finalizer=replace(
                _small_config().finalizer,
                num_importance_samples=None,
                num_mcmc_chains=None,
                adaptive_full_covariance_is=True,
                max_mcmc_chains=5,
                evaluation_batch_size=3,
            ),
        )
        result = blackjax.parismc.trd(_bimodal_logdensity, 2, config=config).run(
            self.next_key(), jnp.full((2,), 0.5)
        )

        exploration = int(result.info.tempered_target_evaluations) + int(
            result.info.parismc_target_evaluations
        )
        self.assertLess(int(result.info.finalizer_target_evaluations), exploration)
        self.assertAlmostEqual(float(jnp.sum(result.weights)), 1.0, places=5)
        self.assertGreater(result.samples.shape[0], 5)

    def test_workflow_accepts_original_single_merge_strategy(self):
        config = replace(
            _small_config(),
            merge_strategy="single",
            merge_warmup_steps=0,
        )
        result = blackjax.parismc.trd(_logdensity, 2, config=config).run(
            self.next_key(), jnp.full((2,), 0.5)
        )

        self.assertGreater(int(result.info.parismc_iterations), 0)

    def test_persistent_low_ess_handoff_is_configurable(self):
        config = replace(
            _small_config(),
            max_iterations=3,
            convergence_warmup=4,
            reseed_enabled=False,
            low_ess_handoff_enabled=True,
            low_ess_handoff_start=1,
            low_ess_handoff_end=None,
            low_ess_handoff_max_fraction=1.0,
            low_ess_handoff_patience=1,
            low_ess_handoff_check_interval=1,
        )
        result = blackjax.parismc.trd(_logdensity, 2, config=config).run(
            self.next_key(), jnp.full((2,), 0.5)
        )

        self.assertTrue(bool(result.info.low_ess_handoff_triggered))
        self.assertEqual(int(result.info.low_ess_handoff_iteration), 1)
        self.assertEqual(int(result.info.parismc_iterations), 1)

    def test_bounded_reseed_keeps_survivors_and_adds_100_seeds(self):
        config = replace(
            _small_config(),
            max_iterations=2,
            reseed_live_threshold=5,
            reseed_stability_iterations=1,
            reseed_num_new_seeds=100,
            reseed_sigma=5.0,
        )
        result = blackjax.parismc.trd(_logdensity, 2, config=config).run(
            self.next_key(), jnp.full((2,), 0.5)
        )

        self.assertEqual(int(result.info.reseed_count), 1)
        self.assertEqual(int(result.info.reseed_iteration), 1)
        self.assertGreater(int(result.parismc_state.n_proc), 100)
        self.assertGreater(
            int(result.info.parismc_target_evaluations),
            int(result.parismc_state.total_evals),
        )

    def test_workflow_reports_phase_progress(self):
        events = []
        algorithm = blackjax.parismc.trd(_logdensity, 2, config=_small_config())
        algorithm.run(
            self.next_key(),
            jnp.full((2,), 0.5),
            progress_fn=lambda phase, completed, total: events.append(
                (phase, completed, total)
            ),
        )

        phases = {event[0] for event in events}
        self.assertEqual(phases, {"tempering", "ParisMC", "TRD finalizer"})
        self.assertEqual(events[-1], ("TRD finalizer", 1, 1))

    def test_diagnostics_can_be_disabled(self):
        events = []
        config = replace(
            _small_config(),
            max_iterations=2,
            convergence_warmup=1,
            convergence_patience=1,
            reseed_live_threshold=5,
            reseed_stability_iterations=1,
            low_ess_handoff_enabled=True,
            low_ess_handoff_start=1,
            low_ess_handoff_patience=1,
        )
        result = blackjax.parismc.trd(_logdensity, 2, config=config).run(
            self.next_key(),
            jnp.full((2,), 0.5),
            progress_fn=lambda phase, completed, total: events.append(
                (phase, completed, total)
            ),
            diagnostics=False,
        )

        self.assertEqual(events, [])
        self.assertEqual(int(result.info.parismc_iterations), 2)
        self.assertEqual(result.info.log_evidence_trace.shape, (0,))
        self.assertEqual(result.info.alive_process_trace.shape, (0,))
        self.assertEqual(int(result.info.reseed_count), 0)
        self.assertFalse(bool(result.info.low_ess_handoff_triggered))

    def test_sparse_progress_without_diagnostics(self):
        events = []
        config = replace(_small_config(), max_iterations=3)
        result = blackjax.parismc.trd(_logdensity, 2, config=config).run(
            self.next_key(),
            jnp.full((2,), 0.5),
            progress_fn=lambda phase, completed, total: events.append(
                (phase, completed, total)
            ),
            diagnostics=False,
            progress_interval=2,
        )

        paris_events = [event for event in events if event[0] == "ParisMC"]
        self.assertEqual(paris_events, [("ParisMC", 1, 3), ("ParisMC", 2, 3), ("ParisMC", 3, 3)])
        self.assertEqual(result.info.log_evidence_trace.shape, (0,))
        self.assertEqual(result.info.alive_process_trace.shape, (0,))

    def test_mode_aware_finalizer_preserves_separated_modes(self):
        config = replace(
            _small_config(),
            n_seed=8,
            max_iterations=6,
            tempered=replace(
                _small_config().tempered,
                num_particles=64,
                max_tempering_steps=8,
            ),
            finalizer=replace(
                _small_config().finalizer,
                num_importance_samples=512,
                num_mcmc_chains=128,
                num_mcmc_steps=4,
            ),
        )
        result = blackjax.parismc.trd(_bimodal_logdensity, 2, config=config).run(
            self.next_key(), jnp.full((2,), 0.5)
        )

        left_mass = jnp.sum(result.weights[result.samples[:, 0] < 0.5])
        right_mass = jnp.sum(result.weights[result.samples[:, 0] >= 0.5])
        self.assertGreater(left_mass, 0.1)
        self.assertGreater(right_mass, 0.1)

    def test_finalizer_mechanics_are_configurable(self):
        finalizer = replace(
            _small_config().finalizer,
            use_local_laplace_covariances=False,
            stratified_component_sampling=False,
            systematic_resampling=False,
            use_component_local_mcmc=False,
            component_weight_exponent=0.0,
            local_covariance_inflation=1.2,
            local_covariance_jitter=1e-5,
        )
        config = replace(_small_config(), finalizer=finalizer)
        result = blackjax.parismc.trd(_logdensity, 2, config=config).run(
            self.next_key(), jnp.full((2,), 0.5)
        )

        self.assertTrue(jnp.isfinite(result.info.log_evidence))
        self.assertGreater(result.samples.shape[0], 8)
        self.assertLessEqual(result.samples.shape[0], 72)
