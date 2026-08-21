use std::fmt;

#[derive(Debug)]
pub enum PlatformError {
    Unsupported(&'static str),
    Win32 {
        call: &'static str,
        code: u32,
        msg: String,
    },
    NoWindow,
    Other(String),
}

pub type Result<T> = std::result::Result<T, PlatformError>;

impl fmt::Display for PlatformError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PlatformError::Unsupported(s) => write!(f, "unsupported platform: {s}"),
            PlatformError::Win32 { call, code, msg } => {
                write!(f, "{call} failed (0x{code:08x}): {msg}")
            }
            PlatformError::NoWindow => write!(f, "the hit surface has not been created yet"),
            PlatformError::Other(s) => write!(f, "{s}"),
        }
    }
}

impl std::error::Error for PlatformError {}

impl serde::Serialize for PlatformError {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        s.serialize_str(&self.to_string())
    }
}

#[cfg(target_os = "windows")]
impl From<::windows::core::Error> for PlatformError {
    fn from(e: ::windows::core::Error) -> Self {
        PlatformError::Win32 {
            call: "win32",
            code: e.code().0 as u32,
            msg: e.message().to_string(),
        }
    }
}
