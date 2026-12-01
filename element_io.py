"""Small helper to talk to a human through an Element (Matrix) room.

Reads these values from pandp/.env :
    MATRIX_HOMESERVER = https://matrix.org           (the server of the BOT account)
    MATRIX_USER       = @your_bot_name:matrix.org     (the BOT account, not your personal one)
    MATRIX_PASSWORD   = password of the bot account
    MATRIX_ROOM_ID    = !abcdef:matrix.org            (Room settings > Advanced > Internal room ID)
    MATRIX_WITNESS    = @your_main_account:matrix.org (optional: only accept replies from this person)

Usage:
    from element_io import ElementChannel
    ch = ElementChannel(); ch.connect()
    ch.send("Hello, how many foxes and rabbits do you see?")
    reply = ch.wait_for_reply(timeout=120)      # text, or None if nobody answered in time
    ch.close()
"""
import asyncio
import os
import time

from dotenv import load_dotenv
from nio import AsyncClient, JoinResponse, LoginResponse, RoomMessageText, SyncResponse

load_dotenv("pandp/.env", override=True)


class ElementChannel:
    def __init__(self):
        self.homeserver = os.environ["MATRIX_HOMESERVER"]
        self.user = os.environ["MATRIX_USER"]
        self.password = os.environ["MATRIX_PASSWORD"]
        self.room_id = os.environ["MATRIX_ROOM_ID"]
        self.witness = os.environ.get("MATRIX_WITNESS")          # optional
        self.loop = asyncio.new_event_loop()
        self.client = AsyncClient(self.homeserver, self.user)

    def _run(self, coro):
        return self.loop.run_until_complete(coro)

    # ---- connect: log in and skip everything that was said before ----
    def connect(self):
        resp = self._run(self.client.login(self.password, device_name="lv-agent"))
        if not isinstance(resp, LoginResponse):
            raise RuntimeError(f"Element login failed: {resp}")
        self._run(self.client.sync(timeout=10000, full_state=True))     # remember where 'now' is
        if self.room_id not in self.client.rooms:                        # not joined yet: accept the invitation
            join = self._run(self.client.join(self.room_id))
            if not isinstance(join, JoinResponse):
                raise RuntimeError(
                    f"The bot could not join the room: {join}\n"
                    "Invite the bot account to the room first (Room info > People > Invite).")
            self._run(self.client.sync(timeout=10000, full_state=True))
        return self

    # ---- send a text message into the room ----
    def send(self, text):
        resp = self._run(self.client.room_send(
            self.room_id, message_type="m.room.message",
            content={"msgtype": "m.text", "body": text}))
        if not hasattr(resp, "event_id"):
            raise RuntimeError(f"Could not send message: {resp}")

    # ---- throw away human messages that arrived but were never read (e.g. a late "ok") ----
    def flush(self):
        self._run(self.client.sync(timeout=1000))

    # ---- wait for the next human message (ignores the bot's own messages) ----
    def wait_for_reply(self, timeout=120):
        return self._run(self._wait(timeout))

    async def _wait(self, timeout):
        deadline = time.time() + timeout
        while time.time() < deadline:
            wait_ms = int(max(1000, min(5000, (deadline - time.time()) * 1000)))
            resp = await self.client.sync(timeout=wait_ms)
            if not isinstance(resp, SyncResponse):
                continue
            room = resp.rooms.join.get(self.room_id)
            if room is None:
                continue
            for ev in room.timeline.events:
                if not isinstance(ev, RoomMessageText) or ev.sender == self.user:
                    continue
                if self.witness and ev.sender != self.witness:
                    continue
                return ev.body
        return None

    def close(self):
        self._run(self.client.close())
        self.loop.close()
