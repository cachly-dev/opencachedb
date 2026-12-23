//! The medium under the write-ahead log. Modelled on NOR flash: erased bytes are `0xff`, a write needs an erased place.

/// Smallest unit the medium erases.
pub const SECTOR: u32 = 4096;

/// The medium failed. What it holds now is unknown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LogError;

pub trait Log {
    /// Usable bytes.
    fn size(&self) -> u32;
    fn read(&mut self, at: u32, buf: &mut [u8]) -> Result<(), LogError>;
    fn write(&mut self, at: u32, data: &[u8]) -> Result<(), LogError>;
    /// Sets bytes to `0xff`. `at` and `len` are multiples of [`SECTOR`].
    fn erase(&mut self, at: u32, len: u32) -> Result<(), LogError>;
    /// Returns once every write is durable.
    fn sync(&mut self) -> Result<(), LogError>;
}

impl<T: Log + ?Sized> Log for &mut T {
    fn size(&self) -> u32 {
        (**self).size()
    }
    fn read(&mut self, at: u32, buf: &mut [u8]) -> Result<(), LogError> {
        (**self).read(at, buf)
    }
    fn write(&mut self, at: u32, data: &[u8]) -> Result<(), LogError> {
        (**self).write(at, data)
    }
    fn erase(&mut self, at: u32, len: u32) -> Result<(), LogError> {
        (**self).erase(at, len)
    }
    fn sync(&mut self) -> Result<(), LogError> {
        (**self).sync()
    }
}

/// A log in RAM. **Not durable**: for tests, the recovery drill and rows that may be lost.
pub struct RamLog<'a>(pub &'a mut [u8]);

impl RamLog<'_> {
    fn part(&mut self, at: u32, len: usize) -> Result<&mut [u8], LogError> {
        let at = at as usize;
        let end = at.checked_add(len).ok_or(LogError)?;
        self.0.get_mut(at..end).ok_or(LogError)
    }
}

impl Log for RamLog<'_> {
    fn size(&self) -> u32 {
        u32::try_from(self.0.len()).unwrap_or(u32::MAX)
    }
    fn read(&mut self, at: u32, buf: &mut [u8]) -> Result<(), LogError> {
        buf.copy_from_slice(self.part(at, buf.len())?);
        Ok(())
    }
    fn write(&mut self, at: u32, data: &[u8]) -> Result<(), LogError> {
        self.part(at, data.len())?.copy_from_slice(data);
        Ok(())
    }
    fn erase(&mut self, at: u32, len: u32) -> Result<(), LogError> {
        self.part(at, len as usize)?.fill(0xff);
        Ok(())
    }
    fn sync(&mut self) -> Result<(), LogError> {
        Ok(())
    }
}
