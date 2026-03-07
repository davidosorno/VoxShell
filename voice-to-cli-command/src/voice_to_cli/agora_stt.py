from __future__ import annotations

import base64
import logging
import threading
import time
import uuid

import httpx
from agora.rtc.agora_service import AgoraService, AgoraServiceConfig
from agora.rtc.agora_base import AudioScenarioType, RTCConnConfig, RtcConnectionPublishConfig
from agora.rtc.rtc_connection import RTCConnection
from agora.rtc.rtc_connection_observer import IRTCConnectionObserver
from agora.rtc.local_user_observer import IRTCLocalUserObserver
from agora_token_builder import RtcTokenBuilder

from voice_to_cli import SttMessage_pb2

logger = logging.getLogger(__name__)

AGORA_REST_BASE = "https://api.agora.io/api/speech-to-text/v1/projects"


class _ConnectionObserver(IRTCConnectionObserver):
    def __init__(self, connected_event: threading.Event) -> None:
        super().__init__()
        self._connected = connected_event

    def on_connected(self, agora_rtc_conn: RTCConnection, conn_info: object, reason: int) -> None:
        logger.info("Connected to Agora channel (reason=%d)", reason)
        self._connected.set()

    def on_disconnected(self, agora_rtc_conn: RTCConnection, conn_info: object, reason: int) -> None:
        logger.warning("Disconnected from Agora channel (reason=%d)", reason)
        self._connected.clear()

    def on_connecting(self, agora_rtc_conn: RTCConnection, conn_info: object, reason: int) -> None:
        logger.debug("Connecting to Agora channel")

    def on_reconnecting(self, agora_rtc_conn: RTCConnection, conn_info: object, reason: int) -> None:
        logger.debug("Reconnecting to Agora channel")

    def on_reconnected(self, agora_rtc_conn: RTCConnection, conn_info: object, reason: int) -> None:
        logger.info("Reconnected to Agora channel")
        self._connected.set()

    def on_connection_failure(self, agora_rtc_conn: RTCConnection, conn_info: object, reason: int) -> None:
        logger.error("Connection failed (reason=%d)", reason)

    def on_user_joined(self, agora_rtc_conn: RTCConnection, user_id: str) -> None:
        logger.info("User joined channel: %s", user_id)

    def on_user_left(self, agora_rtc_conn: RTCConnection, user_id: str, reason: int) -> None:
        logger.info("User left channel: %s (reason=%d)", user_id, reason)


class _LocalUserObserver(IRTCLocalUserObserver):
    def __init__(self, manager: AgoraChannelManager) -> None:
        super().__init__()
        self._manager = manager

    def on_stream_message(
        self,
        agora_local_user: object,
        user_id: str,
        stream_id: int,
        data: bytes,
        length: int,
    ) -> None:
        self._manager._handle_stream_message(user_id, data)


class AgoraChannelManager:
    def __init__(
        self,
        app_id: str,
        app_certificate: str,
        customer_key: str,
        customer_secret: str,
        channel_name: str,
        publisher_uid: int,
        stt_bot_uid: str,
        language: str = "en-US",
        sample_rate: int = 16000,
        channels: int = 1,
    ) -> None:
        self._app_id = app_id
        self._app_certificate = app_certificate
        self._customer_key = customer_key
        self._customer_secret = customer_secret
        self._channel_name = channel_name
        self._publisher_uid = publisher_uid
        self._stt_bot_uid = stt_bot_uid
        self._language = language
        self._sample_rate = sample_rate
        self._channels = channels

        self._agora_service: AgoraService | None = None
        self._connection: RTCConnection | None = None
        self._connected = threading.Event()
        self._stt_agent_id: str | None = None

        self._transcription_buffer: list[str] = []
        self._transcription_complete = threading.Event()
        self._transcription_lock = threading.Lock()

        self._http_client = httpx.Client(timeout=30.0)

    def start(self) -> None:
        logger.info("Starting Agora channel manager")

        # Init Agora service
        config = AgoraServiceConfig()
        config.appid = self._app_id
        config.enable_audio_processor = True
        config.enable_audio_device = False

        self._agora_service = AgoraService()
        self._agora_service.initialize(config)

        # Create RTC connection
        conn_config = RTCConnConfig(
            auto_subscribe_audio=True,
            auto_subscribe_video=False,
            client_role_type=1,  # Broadcaster
            channel_profile=1,  # Live broadcasting
        )
        publish_config = RtcConnectionPublishConfig(
            is_publish_audio=True,
            is_publish_video=False,
        )
        self._connection = self._agora_service.create_rtc_connection(
            conn_config, publish_config
        )

        # Register observers
        self._conn_observer = _ConnectionObserver(self._connected)
        self._connection.register_observer(self._conn_observer)

        local_user = self._connection.get_local_user()
        self._local_user_observer = _LocalUserObserver(self)
        self._connection.register_local_user_observer(self._local_user_observer)
        local_user.set_audio_scenario(AudioScenarioType.AUDIO_SCENARIO_DEFAULT)
        local_user.set_playback_audio_frame_before_mixing_parameters(
            self._channels, self._sample_rate
        )
        local_user.subscribe_all_audio()

        # Generate token (role=1 is publisher, expire = now + 24h)
        privilege_expired_ts = int(time.time()) + 86400
        token = RtcTokenBuilder.buildTokenWithUid(
            self._app_id,
            self._app_certificate,
            self._channel_name,
            self._publisher_uid,
            1,  # Role: publisher
            privilege_expired_ts,
        )

        # Connect to channel
        self._connection.connect(
            token, self._channel_name, str(self._publisher_uid)
        )

        if not self._connected.wait(timeout=10.0):
            raise TimeoutError("Failed to connect to Agora channel within 10s")

        logger.info("Connected to channel '%s' as UID %d", self._channel_name, self._publisher_uid)

        # Start STT agent via REST API
        self._start_stt_agent()
        self._poll_agent_status()

    def stop(self) -> None:
        logger.info("Stopping Agora channel manager")
        self._stop_stt_agent()
        if self._connection:
            self._connection.disconnect()
            self._connection.release()
            self._connection = None
        if self._agora_service:
            self._agora_service.release()
            self._agora_service = None
        self._http_client.close()

    def push_audio(self, pcm_data: bytes, sample_rate: int, num_channels: int) -> None:
        if not self._connection:
            logger.warning("No connection, dropping audio")
            return
        self._connection.push_audio_pcm_data(bytearray(pcm_data), sample_rate, num_channels)

    def wait_for_transcription(self, timeout: float = 10.0) -> str:
        if self._transcription_complete.wait(timeout=timeout):
            with self._transcription_lock:
                text = " ".join(self._transcription_buffer)
                return text.strip()

        with self._transcription_lock:
            if self._transcription_buffer:
                text = " ".join(self._transcription_buffer)
                logger.warning("Transcription timed out, returning partial: %s", text)
                return text.strip()
        logger.warning("Transcription timed out with no results")
        return ""

    def clear_transcription(self) -> None:
        with self._transcription_lock:
            self._transcription_buffer.clear()
        self._transcription_complete.clear()

    def _handle_stream_message(self, user_id: str, data: bytes) -> None:
        try:
            msg = SttMessage_pb2.Text()
            msg.ParseFromString(data)

            with self._transcription_lock:
                for word in msg.words:
                    self._transcription_buffer.append(word.text)
                    if word.is_final:
                        self._transcription_complete.set()

            if msg.words:
                texts = [w.text for w in msg.words]
                logger.debug("STT words received: %s", texts)
        except Exception:
            logger.exception("Failed to parse STT stream message")

    def _rest_auth_header(self) -> dict[str, str]:
        credentials = f"{self._customer_key}:{self._customer_secret}"
        encoded = base64.b64encode(credentials.encode()).decode()
        return {
            "Authorization": f"Basic {encoded}",
            "Content-Type": "application/json",
        }

    def _start_stt_agent(self) -> None:
        url = f"{AGORA_REST_BASE}/{self._app_id}/join"
        agent_name = f"stt-agent-{uuid.uuid4().hex[:8]}"

        payload = {
            "languages": [self._language],
            "maxIdleTime": 3600,
            "rtcConfig": {
                "channelName": self._channel_name,
                "subBotUid": str(self._publisher_uid),
                "pubBotUid": self._stt_bot_uid,
            },
            "name": agent_name,
        }

        logger.info("Starting STT agent '%s' on channel '%s'", agent_name, self._channel_name)
        response = self._http_client.post(url, json=payload, headers=self._rest_auth_header())
        response.raise_for_status()

        data = response.json()
        self._stt_agent_id = data.get("agentId") or data.get("agent_id")
        logger.info("STT agent started: %s", self._stt_agent_id)

    def _poll_agent_status(self) -> None:
        if not self._stt_agent_id:
            logger.warning("No STT agent ID to poll")
            return

        url = f"{AGORA_REST_BASE}/{self._app_id}/agents/{self._stt_agent_id}"
        deadline = time.monotonic() + 10.0

        while time.monotonic() < deadline:
            try:
                response = self._http_client.get(url, headers=self._rest_auth_header())
                if response.status_code == 200:
                    status = response.json().get("status", "")
                    logger.debug("STT agent status: %s", status)
                    if status.upper() in ("RUNNING", "STARTED"):
                        logger.info("STT agent is running")
                        return
            except Exception:
                logger.debug("Polling STT agent status...")
            time.sleep(0.5)

        logger.warning("STT agent status polling timed out, proceeding anyway")

    def _stop_stt_agent(self) -> None:
        if not self._stt_agent_id:
            return

        url = f"{AGORA_REST_BASE}/{self._app_id}/agents/{self._stt_agent_id}/leave"
        try:
            response = self._http_client.post(url, json={}, headers=self._rest_auth_header())
            logger.info("STT agent stop response: %d", response.status_code)
        except Exception:
            logger.exception("Failed to stop STT agent")
