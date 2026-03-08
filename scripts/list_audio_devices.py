"""List all available audio input devices on the system."""
import sounddevice as sd


def main() -> None:
    print("Available Audio Input Devices")
    print("=" * 60)

    devices = sd.query_devices()
    found = False

    for index, device in enumerate(devices):
        if device["max_input_channels"] > 0:
            found = True
            marker = " [DEFAULT]" if index == sd.default.device[0] else ""
            print(f"  [{index}] {device['name']}{marker}")
            print(f"       Channels: {device['max_input_channels']}")
            print(f"       Sample Rate: {device['default_samplerate']} Hz")
            print()

    if not found:
        print("  No input devices found.")
        print("  Check your microphone connection and audio drivers.")


if __name__ == "__main__":
    main()
