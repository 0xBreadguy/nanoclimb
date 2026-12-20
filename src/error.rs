use std::{fmt, io, path::PathBuf};

#[derive(Debug)]
pub enum Error {
    Usage(String),
    Io {
        context: &'static str,
        path: PathBuf,
        source: io::Error,
    },
    Json {
        context: &'static str,
        source: serde_json::Error,
    },
    PlanInvalid(String),
    EvalFailed {
        code: Option<i32>,
        detail: String,
    },
    AgentFailed {
        phase: &'static str,
        detail: String,
    },
    Auth(String),
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub(crate) fn io(context: &'static str, path: impl Into<PathBuf>, source: io::Error) -> Self {
        let path = path.into();
        assert_ne!(context, "");
        Self::Io {
            context,
            path,
            source,
        }
    }

    pub(crate) fn json(context: &'static str, source: serde_json::Error) -> Self {
        assert_ne!(context, "");
        Self::Json { context, source }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Usage(message) => write!(formatter, "{message}"),
            Self::Io {
                context,
                path,
                source,
            } => write!(formatter, "{context} ({}): {source}", path.display()),
            Self::Json { context, source } => write!(formatter, "{context}: {source}"),
            Self::PlanInvalid(detail) => write!(formatter, "invalid research plan: {detail}"),
            Self::EvalFailed {
                code: Some(code),
                detail,
            } => write!(formatter, "evaluation exited with {code}: {detail}"),
            Self::EvalFailed { code: None, detail } => {
                write!(formatter, "evaluation failed: {detail}")
            }
            Self::AgentFailed { phase, detail } => {
                write!(formatter, "{phase} agent failed: {detail}")
            }
            Self::Auth(detail) => write!(formatter, "authentication failed: {detail}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Json { source, .. } => Some(source),
            Self::Usage(_)
            | Self::PlanInvalid(_)
            | Self::EvalFailed { .. }
            | Self::AgentFailed { .. }
            | Self::Auth(_) => None,
        }
    }
}
