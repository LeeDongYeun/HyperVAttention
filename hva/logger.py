import loguru


class TqdmLogger:
    def __init__(self, original_stream):
        self.original_stream = original_stream
        self.last_line = ""
        self.encoding = getattr(original_stream, 'encoding', 'utf-8')
    
    def isatty(self):
        return True

    def write(self, buf):
        self.original_stream.write(buf)
        if buf.strip():
            self.last_line = buf.strip()

    def flush(self):
        self.original_stream.flush()
    
    def fileno(self):
        return self.original_stream.fileno()

    def save_final_log(self):
        if "100%" in self.last_line:
            clean_log = self.last_line.replace('\r', '').replace('\n', '').strip()
            logger.info(clean_log)

def _get_logger():
    return loguru.logger


logger = _get_logger()
