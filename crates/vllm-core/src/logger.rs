use tracing::Level;
use tracing_subscriber::{fmt, layer::SubscriberExt, util::SubscriberInitExt};

pub fn init_logger() {
    let subscriber = tracing_subscriber::registry()
        .with(
            fmt::layer()
                .with_target(true)
                .with_thread_ids(true)
                .with_file(true)
                .with_line_number(true)
        )
        .with(
            tracing_subscriber::filter::LevelFilter::from_level(Level::INFO)
        );
    
    subscriber.init();
}

pub fn init_logger_debug() {
    let subscriber = tracing_subscriber::registry()
        .with(
            fmt::layer()
                .with_target(true)
                .with_thread_ids(true)
                .with_file(true)
                .with_line_number(true)
        )
        .with(
            tracing_subscriber::filter::LevelFilter::from_level(Level::DEBUG)
        );
    
    subscriber.init();
}