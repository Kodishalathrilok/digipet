//! Failures at the agent boundary.
//!
//! Kept in one place because these are the messages an untrusted provider can
//! cause. None of them may leak a filesystem path: an error string is just as
//! good an exfiltration channel as a result field, and a model that can make
//! the app say "rejected: C:\\Users\\kodis\\OneDrive\\Desktop\\taxes.pdf" has
//! learned something it was never given.

/// A tool call that could not run.
#[derive(Debug, Clone, PartialEq)]
pub enum ToolError {
    /// The name was not on the allowlist.
    UnknownTool(String),
    /// The payload did not deserialise into the tool's typed arguments.
    MalformedArguments(String),
    /// A well-formed id that resolves to nothing.
    NotFound(String),
    /// Well-formed and resolvable, but refused by policy or by the state
    /// machine -- e.g. delivering a directory, or a second delivery at once.
    Rejected(String),
    /// A subsystem was not available (index still building, database locked).
    Unavailable(String),
}

impl std::fmt::Display for ToolError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ToolError::UnknownTool(t) => write!(f, "unknown tool: {t}"),
            ToolError::MalformedArguments(m) => write!(f, "malformed arguments: {m}"),
            ToolError::NotFound(m) => write!(f, "not found: {m}"),
            ToolError::Rejected(m) => write!(f, "rejected: {m}"),
            ToolError::Unavailable(m) => write!(f, "unavailable: {m}"),
        }
    }
}

impl std::error::Error for ToolError {}

/// A whole request that could not be served.
#[derive(Debug, Clone, PartialEq)]
pub enum AgentError {
    /// The provider produced something that is not a valid action.
    BadOutput(String),
    /// The provider was never reached, or answered with nothing to read: a
    /// refused connection, an exhausted quota, a 503, a reply that could not
    /// be read off the socket.
    ///
    /// Distinct from `BadOutput` because the two mean opposite things about
    /// the model. `BadOutput` is evidence about a model that answered;
    /// `Unreachable` is the absence of evidence. Collapsing them is what let
    /// 56 quota rejections be recorded as 56 malformed replies, and scored
    /// `gemini-3.8-flash` below a model a third its size.
    Unreachable(String),
    /// `MAX_AGENT_STEPS` reached without a conclusion.
    StepLimit,
    /// The same call repeated with no new information.
    Looping,
    /// A request arrived while one was still running, or too soon after.
    RateLimited(String),
    Tool(ToolError),
}

impl std::fmt::Display for AgentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AgentError::BadOutput(m) => write!(f, "the assistant produced an invalid action: {m}"),
            AgentError::Unreachable(m) => write!(f, "the assistant could not be reached: {m}"),
            AgentError::StepLimit => write!(f, "gave up after too many steps"),
            AgentError::Looping => write!(f, "stopped: the same step was repeating"),
            AgentError::RateLimited(m) => write!(f, "{m}"),
            AgentError::Tool(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for AgentError {}

impl From<ToolError> for AgentError {
    fn from(e: ToolError) -> AgentError {
        AgentError::Tool(e)
    }
}
