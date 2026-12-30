"""ロボット側（フロントエンド）の設定。環境変数から読む。設計書 §3.1。

**環境変数の名前は、移行前の ``robot/`` と同じ**（``EC_*``・``PROACTIVE_*``・``GATE_*``・``GAZE_*``・
``PC_HOST``・``PC_PORT``）なので、実機の起動スクリプトをそのまま使える。接頭辞は付けない。
しきい値は実機で調整するもの（初期値は旧実装のまま）。判断ロジックはこの設定を引数で受け取り、
環境変数を直接読まない（テストで値を差し替えられるように）。
"""

from __future__ import annotations

from typing import Any

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from ..memory.familiarity import FamiliaritySettings


class _Env(BaseSettings):
    """接頭辞なし・名前は各フィールドの別名（旧実装の環境変数名）。"""

    model_config = SettingsConfigDict(extra="ignore", populate_by_name=True)


class EyeContactSettings(_Env):
    """アイコンタクト判定のしきい値。相手が本当にこちらを見ているときだけ True にする（保守的に）。"""

    frontal_max: float = Field(
        0.35, alias="EC_FRONTAL_MAX", gt=0, description="|鼻-両目中点|/両目間（左右の正面度）"
    )
    level_max: float = Field(
        0.35, alias="EC_LEVEL_MAX", gt=0, description="両目の高さのズレ/両目間（傾き）"
    )
    face_min_frac: float = Field(
        0.14, alias="EC_FACE_MIN_FRAC", gt=0, le=1, description="顔幅/画面幅（近いほど関心がある）"
    )
    center_max: float = Field(
        0.35, alias="EC_CENTER_MAX", gt=0, description="|dx|,|dy|（こちらへ顔を向けている）"
    )
    vert_min: float = Field(
        0.15, alias="EC_VERT_MIN", description="鼻が両目より下にある度合いの下限（下向きを弾く）"
    )
    vert_max: float = Field(1.6, alias="EC_VERT_MAX", description="同、上限（上向きすぎを弾く）")
    grace_s: float = Field(
        0.4, alias="EC_GRACE", ge=0, description="この時間、生の検知が無いとアイコンタクトを解除"
    )


class ProactiveSettings(_Env):
    """自発発話。タイマー式の話しかけは無い（相手がじっと見ているときなど、契機があるときだけ）。"""

    enabled: bool = Field(True, alias="PROACTIVE_ENABLED")
    engage_s: float = Field(
        2.0, alias="PROACTIVE_ENGAGE_SEC", gt=0, description="この秒数、目が合い続けたら声をかける"
    )
    min_gap_s: float = Field(
        15.0, alias="PROACTIVE_MIN_GAP", ge=0, description="自発発話どうしの最小間隔"
    )
    see_off_min_stay_s: float = Field(
        60.0,
        alias="PROACTIVE_SEE_OFF_MIN_STAY",
        ge=0,
        description="この秒数以上いた人が帰るときだけ、見送りの一言をかける（通りすがりには言わない）",
    )
    response_wait_s: float = Field(
        10.0,
        alias="PROACTIVE_RESPONSE_WAIT",
        ge=0,
        description="応答を頼んでから最初の文が届くまで、この秒数は割り込まない（届かなければ諦める）",
    )
    poll_s: float = Field(
        0.5, alias="PROACTIVE_POLL_SEC", gt=0, description="アイコンタクト判定の粒度"
    )


class GateSettings(_Env):
    """発話を「自分に向けられた」とみなす条件。"""

    eye_s: float = Field(
        0.5,
        alias="GATE_EYE_SEC",
        ge=0,
        description="発話時点までの継続アイコンタクトの秒数。ちら見では応答しない",
    )


class FloorSettings(_Env):
    """宛先判定（FloorManager。設計書 §3.3）の重みとしきい値。迷ったら黙る（しきい値は高め）。"""

    names: str = Field(
        "リーチ,りーち,レイチ,れいち,reachy",
        alias="FLOOR_NAMES",
        description="ロボットの名前（STT の表記ゆれ。カンマ区切り）",
    )
    respond_at: float = Field(3.0, alias="FLOOR_RESPOND_AT", description="この点以上で応答する")
    backchannel_at: float = Field(
        1.5, alias="FLOOR_BACKCHANNEL_AT", description="この点以上でうなずく（応答まではしない）"
    )
    eye_ratio_strong: float = Field(0.6, alias="FLOOR_EYE_RATIO_STRONG", ge=0, le=1)
    eye_ratio_weak: float = Field(0.3, alias="FLOOR_EYE_RATIO_WEAK", ge=0, le=1)
    follow_up_s: float = Field(
        15.0,
        alias="FLOOR_FOLLOW_UP_S",
        ge=0,
        description="ロボットの質問からこの秒数以内は返事とみなす",
    )
    recent_turn_s: float = Field(
        8.0,
        alias="FLOOR_RECENT_TURN_S",
        ge=0,
        description="ロボットの発話の直後は会話の続きとみなす",
    )

    def name_list(self) -> tuple[str, ...]:
        return tuple(n.strip().casefold() for n in self.names.split(",") if n.strip())


class GazeSettings(_Env):
    """視線の追従（首の制御）。向きは実機で確認した値。"""

    enabled: bool = Field(True, alias="GAZE_ENABLED")
    kp_yaw: float = Field(3.0, alias="GAZE_KP_YAW", gt=0)
    kp_pitch: float = Field(2.5, alias="GAZE_KP_PITCH", gt=0)
    yaw_sign: float = Field(-1.0, alias="GAZE_YAW_SIGN")
    pitch_sign: float = Field(1.0, alias="GAZE_PITCH_SIGN")
    debug: bool = Field(False, alias="GAZE_DEBUG")


class ServerLinkSettings(_Env):
    """GPU サーバーへの接続。トークンはロボットとサーバーで同じ値（ログには出ない）。"""

    host: str = Field("localhost", alias="PC_HOST", description="サーバーのホスト名（mDNS 名など）")
    port: int = Field(8765, alias="PC_PORT", ge=1, le=65535)
    robot_id: str = Field("reachy-mini", alias="REACHY_ROBOT_ID", min_length=1, max_length=64)
    token: SecretStr | None = Field(None, alias="REACHY_SERVER_TOKEN", min_length=16)

    @property
    def session_url(self) -> str:
        return f"ws://{self.host}:{self.port}/v1/session"

    @property
    def http_url(self) -> str:
        return f"http://{self.host}:{self.port}"


class ClipsSettings(_Env):
    """サーバーが配る事前合成の音声（フィラー・定型挨拶）のキャッシュ。サーバーが落ちていても使える。"""

    dir: str = Field("data/robot/clips", alias="REACHY_CLIPS_DIR")


class TrackerSettings(_Env):
    """多人数の顔トラッカー（#41）。実機のカメラで調整するしきい値。"""

    iou_min: float = Field(
        0.3, alias="TRACK_IOU_MIN", ge=0, le=1, description="同じ顔とみなす最小の重なり（IoU）"
    )
    center_dist_max: float = Field(
        0.6,
        alias="TRACK_CENTER_DIST_MAX",
        gt=0,
        description="重なりが足りなくても、中心が顔の大きさの何倍以内なら同じ顔とみなすか",
    )
    min_hits: int = Field(
        2, alias="TRACK_MIN_HITS", ge=1, description="何フレーム続けて映ったら、人として報告するか"
    )
    max_age_s: float = Field(
        1.0, alias="TRACK_MAX_AGE_S", gt=0, description="映らなくなってから、同じ人として待つ秒数"
    )


class RecordingSettings(_Env):
    """セッションの記録（#37）。文字起こしが入るので、既定ではオフ。"""

    enabled: bool = Field(False, alias="REACHY_RECORD")
    dir: str = Field("data/robot/sessions", alias="REACHY_RECORD_DIR")
    retention_days: float = Field(14, alias="REACHY_RECORD_RETENTION_DAYS", gt=0)


class MemorySettings(_Env):
    """人物メモリ（SQLite と keyring。#47）。ディレクトリは 0700、ファイルは 0600 で作る。"""

    dir: str = Field("data/robot/memory", alias="REACHY_MEMORY_DIR")
    max_embeddings: int = Field(
        8, alias="PERSON_MAX_EMB", ge=1, description="1 人あたり保持する顔の埋め込みの上限"
    )
    visit_reentry_s: float = Field(
        600,
        alias="REACHY_VISIT_REENTRY_S",
        ge=0,
        description="この秒数以内の再入室は、同じ来訪の続きとして数える",
    )
    max_facts: int = Field(
        30, alias="REACHY_FACT_MAX", ge=1, description="1 人あたり覚えておく事実の上限"
    )
    unnamed_retention_days: float = Field(
        30,
        alias="REACHY_UNNAMED_RETENTION_DAYS",
        gt=0,
        description="名前のない人物を、最後の来訪からこの日数で自動削除する",
    )
    fam_daily_window_days: int = Field(7, alias="FAM_DAILY_WINDOW_DAYS", ge=1)
    fam_daily_min_days: int = Field(5, alias="FAM_DAILY_MIN_DAYS", ge=1)
    fam_regular_window_days: int = Field(30, alias="FAM_REGULAR_WINDOW_DAYS", ge=1)
    fam_regular_min_visits: int = Field(4, alias="FAM_REGULAR_MIN_VISITS", ge=1)
    fam_long_absence_days: int = Field(14, alias="FAM_LONG_ABSENCE_DAYS", ge=1)

    def familiarity(self) -> FamiliaritySettings:
        return FamiliaritySettings(
            self.fam_daily_window_days,
            self.fam_daily_min_days,
            self.fam_regular_window_days,
            self.fam_regular_min_visits,
            self.fam_long_absence_days,
        )


class FrontSettings(_Env):
    """ロボット側の設定すべて。``FrontSettings()`` で環境変数から読む。"""

    eye_contact: EyeContactSettings = Field(default_factory=lambda: EyeContactSettings())  # pyright: ignore[reportCallIssue]
    proactive: ProactiveSettings = Field(default_factory=lambda: ProactiveSettings())  # pyright: ignore[reportCallIssue]
    gate: GateSettings = Field(default_factory=lambda: GateSettings())  # pyright: ignore[reportCallIssue]
    floor: FloorSettings = Field(default_factory=lambda: FloorSettings())  # pyright: ignore[reportCallIssue]
    gaze: GazeSettings = Field(default_factory=lambda: GazeSettings())  # pyright: ignore[reportCallIssue]
    server: ServerLinkSettings = Field(default_factory=lambda: ServerLinkSettings())  # pyright: ignore[reportCallIssue]
    clips: ClipsSettings = Field(default_factory=lambda: ClipsSettings())  # pyright: ignore[reportCallIssue]
    tracker: TrackerSettings = Field(default_factory=lambda: TrackerSettings())  # pyright: ignore[reportCallIssue]
    memory: MemorySettings = Field(default_factory=lambda: MemorySettings())  # pyright: ignore[reportCallIssue]
    recording: RecordingSettings = Field(default_factory=lambda: RecordingSettings())  # pyright: ignore[reportCallIssue]

    def dump(self) -> dict[str, Any]:
        """起動時のログ用。トークンは値を出さず、設定の有無だけ示す。"""
        out = self.model_dump(mode="json", exclude={"server": {"token"}})
        out["server"]["token"] = "**********" if self.server.token else None
        return out


__all__ = [
    "ClipsSettings",
    "EyeContactSettings",
    "FloorSettings",
    "FrontSettings",
    "GateSettings",
    "GazeSettings",
    "MemorySettings",
    "ProactiveSettings",
    "RecordingSettings",
    "ServerLinkSettings",
    "TrackerSettings",
]
