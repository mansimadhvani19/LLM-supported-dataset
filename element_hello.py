"""First test: the bot logs in, says hello in the room, and waits up to 90 seconds for your reply."""
from element_io import ElementChannel

ch = ElementChannel()
ch.connect()
print("logged in")
ch.send("Hello from the LV agent. Please reply with any text, for example: 50 foxes and 150 rabbits.")
print("message sent, waiting for your reply in Element ...")
reply = ch.wait_for_reply(timeout=90)
print("reply received:", reply)
ch.close()
