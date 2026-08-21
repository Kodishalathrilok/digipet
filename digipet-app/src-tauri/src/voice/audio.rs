//! Microphone presence, and nothing more.
//!
//! DigiPet never captures, buffers, or writes audio itself -- the recogniser
//! opens the device, consumes the stream, and hands back text. That is a
//! deliberate boundary rather than a convenience: there is no code here that
//! could accidentally leave a recording of the user on disk, because there is
//! no code here that ever holds a sample.
//!
//! What is left is the one question worth answering before the user presses
//! talk: is there a capture device at all? Answering it early turns a
//! confusing silence into "no microphone found".

use super::models::VoiceError;

#[cfg(windows)]
pub fn microphone_count() -> Result<usize, VoiceError> {
    use windows::Win32::Media::Audio::{
        eCapture, IMMDeviceEnumerator, MMDeviceEnumerator, DEVICE_STATE_ACTIVE,
    };
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoUninitialize, CLSCTX_ALL, COINIT_APARTMENTTHREADED,
    };

    unsafe {
        // This can be called from any thread, including one Tauri has already
        // put into an MTA. `RPC_E_CHANGED_MODE` means exactly that -- COM is
        // usable, just not in the apartment asked for -- so it is not an
        // error here. Only balance the uninitialise when the initialise
        // actually took, or this decrements someone else's refcount.
        let hr = CoInitializeEx(None, COINIT_APARTMENTTHREADED);
        let initialized_here = hr.is_ok();

        let result = (|| {
            let enumerator: IMMDeviceEnumerator =
                CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)
                    .map_err(|e| VoiceError::Platform(format!("device enumerator: {e}")))?;
            let devices = enumerator
                .EnumAudioEndpoints(eCapture, DEVICE_STATE_ACTIVE)
                .map_err(|e| VoiceError::Platform(format!("enumerate capture devices: {e}")))?;
            let n = devices
                .GetCount()
                .map_err(|e| VoiceError::Platform(format!("device count: {e}")))?;
            Ok(n as usize)
        })();

        if initialized_here {
            CoUninitialize();
        }
        result
    }
}

#[cfg(not(windows))]
pub fn microphone_count() -> Result<usize, VoiceError> {
    Err(VoiceError::Unsupported)
}
