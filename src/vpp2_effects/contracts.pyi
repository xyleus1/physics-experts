"""Type-only integration points for the dense RoboDojo VPP2 research pilot.

The release adapter serves one environment at a time (B=1). The effect expert
may batch independent examples. Shape annotations document axis order. Model
implementations supply torch.Tensor and choose their own video-context type.
"""

from typing import Annotated, Literal, NamedTuple, Protocol, TypeAlias, TypeVar

from torch import Tensor

RGB: TypeAlias = Annotated[Tensor, "uint8 [B,H,W,3], native camera RGB"]
EE16: TypeAlias = Annotated[Tensor, "float [B,16], measured absolute EE16"]
PhysicalChunk: TypeAlias = Annotated[Tensor, "float32 [B,32,16], absolute EE16"]
PhysicalPrefix: TypeAlias = Annotated[Tensor, "float32 [B,24,16], absolute EE16"]
NormalizedChunk: TypeAlias = Annotated[Tensor, "float [B,32,16], action z-scores"]
Vector4: TypeAlias = Annotated[Tensor, "float32 [B,4], ordered left x,y then right x,y"]
Pose2: TypeAlias = Annotated[Tensor, "float32 [B,3], x metres, y metres, yaw radians"]
Mask: TypeAlias = Annotated[Tensor, "bool [B]"]
Scalar: TypeAlias = Annotated[Tensor, "float32 [B]"]
VideoOut = TypeVar("VideoOut", covariant=True)
VideoIn = TypeVar("VideoIn", contravariant=True)
ObservationT = TypeVar("ObservationT", contravariant=True)

class RawViews(NamedTuple):
    head: RGB
    left_wrist: RGB
    right_wrist: RGB
    timestamp_s: Scalar

class SceneEstimate(NamedTuple):
    """A CAD-origin block/pad estimate at one decision time in the calibrated table frame.

    A cached pad keeps its original timestamp. Per-episode goal-provider state
    is discarded at reset. The refiner consumes only usable rows.
    """
    block_pose: Pose2
    goal_pose: Pose2
    block_timestamp_s: Scalar
    goal_timestamp_s: Scalar
    block_visible: Mask
    goal_visible: Mask
    pose_confidence: Scalar
    usable: Mask
    aligned: Mask
    frame_id: str
    source: Literal["rgb_estimator", "oracle_state"]

class EffectHistory(NamedTuple):
    """Four adjacent native 25 Hz samples ending at the decision time.

    features packs measured EE16, preceding executed command EE16, block x/y,
    sin(yaw), cos(yaw), and block visibility, in that order. The validity mask
    is a separate input. At episode start, missing slots repeat the first
    sample with validity false. Seed the first preceding command with the
    measured starting pose. Keep accepted EE quaternion signs continuous.
    """
    features: Annotated[Tensor, "float32 [B,4,37]"]
    valid: Annotated[Tensor, "bool [B,4]"]
    timestamps_s: Annotated[Tensor, "float64 [B,4]"]

class Proposal(NamedTuple):
    """Both tensors describe the same draw, before any execution-prefix slicing."""
    normalized: NormalizedChunk
    physical: PhysicalChunk
    codec_id: str
    action_seed: int
    video_seed: int

class VideoProvider(Protocol[ObservationT, VideoOut]):
    def encode(
        self, observation: ObservationT, instruction: str, video_seed: int
    ) -> VideoOut:
        """Return an opaque, read-only context carrying the draw's video seed.

        For VPP2, observation includes measured EE16 and the current
        per-environment video history. The upstream prefill uses its state
        codec and appends the proprio token before building the video K/V.
        """
        ...

class CleanHook(Protocol):
    def __call__(
        self, clean: NormalizedChunk, *, step_index: int, sigma: float, delta_sigma: float
    ) -> NormalizedChunk:
        """Return the additive normalized clean displacement, including zero tail.

        The provider binds this hook to the current observation and codec. The
        sampler applies velocity -= displacement/sigma at the designated
        positive sigma, using the actual signed grid step. Abstention returns
        a zero tensor. No sampler or video gradients enter the expert.
        """
        ...

class ActionProvider(Protocol[VideoIn]):
    def propose(
        self, video_context: VideoIn, proprio: EE16, action_seed: int,
        clean_hook: CleanHook | None = ...,
    ) -> Proposal:
        """Generate 32 native commands using measured proprio from the same decision.

        The release adapter reuses the proprio-conditioned context from
        video prefill. It must append the proprio token exactly once.
        """
        ...

class ActionCodec(Protocol):
    codec_id: str
    def decode(self, normalized: NormalizedChunk) -> PhysicalChunk: ...
    def encode(self, physical: PhysicalChunk) -> NormalizedChunk: ...
    def encode_prefix_difference(
        self, base: PhysicalChunk, corrected: PhysicalPrefix
    ) -> NormalizedChunk:
        """Compute encode(corrected) minus encode(base) on the prefix and zero rows 24..31."""
        ...

class GoalProvider(Protocol):
    def observe(
        self, raw_rgb: RawViews, proprio_history: Annotated[Tensor, "float32 [B,4,16]"]
    ) -> SceneEstimate: ...
    def reset(self) -> None: ...

class PlanarBasis(Protocol):
    def __call__(self, coefficients: Vector4) -> PhysicalPrefix:
        """Return an EE16 *offset* in the command frame. For i=0..23 apply
        0.004 m * sin(pi*i/23)^2 to channels 0,1,8,9. Other offsets are zero.
        The pilot fixes the table axes parallel to the environment x/y axes.
        """
        ...

class Effect(NamedTuple):
    """Predicted terminal displacement relative to the observed initial block pose."""
    displacement: Pose2
    contact_change_probability: Scalar

class LinearEffect(NamedTuple):
    """M indexes bootstrap members (M=1 for single-expert comparisons).

    The optimizer uses the member mean. For the gate, rescore the proposed
    physical prefix via each member's predict call, or via its affine model.
    """
    nominal: Effect
    jacobian: Annotated[Tensor, "float32 [B,3,4], per dimensionless coefficient"]
    member_displacements: Annotated[Tensor, "float32 [M,B,3]"]
    member_jacobians: Annotated[Tensor, "float32 [M,B,3,4]"]

class EffectExpert(Protocol):
    def predict(self, history: EffectHistory, physical_prefix: PhysicalPrefix) -> Effect: ...
    def linearize(
        self, history: EffectHistory, physical_prefix: PhysicalPrefix, basis: PlanarBasis
    ) -> LinearEffect: ...

class Decision(NamedTuple):
    prefix: PhysicalPrefix
    coefficients: Vector4
    predicted_gain: Scalar
    uncertainty: Scalar
    accepted: Mask
    reasons: tuple[str, ...]  # One acceptance or abstention reason per batch item.

class PrefixRefiner(Protocol):
    def refine(
        self, scene: SceneEstimate, history: EffectHistory, proposal: Proposal
    ) -> Decision: ...
    def refine_clean(
        self, scene: SceneEstimate, history: EffectHistory, physical_prefix: PhysicalPrefix
    ) -> Decision:
        """Use the same correction rule on a physically decoded clean estimate."""
        ...
