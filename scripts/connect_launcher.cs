using System;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Security.Cryptography;

internal static class ConnectLauncher
{
    private static int Main(string[] args)
    {
        bool selfTest = args.Length == 1 && args[0] == "--self-test";
        if (!Environment.Is64BitProcess || (args.Length != 0 && !selfTest))
            return 2;

        string directory = Path.Combine(Path.GetTempPath(), "RUDRA-Connect-" + Guid.NewGuid().ToString("N"));
        try
        {
            Directory.CreateDirectory(directory);
            string zip = Path.Combine(directory, "runtime.zip");
            using (Stream source = Assembly.GetExecutingAssembly().GetManifestResourceStream("RUDRA.Runtime"))
            using (FileStream target = File.Open(zip, FileMode.CreateNew))
                source.CopyTo(target);
            using (FileStream source = File.OpenRead(zip))
            using (SHA256 sha = SHA256.Create())
            {
                string hash = BitConverter.ToString(sha.ComputeHash(source)).Replace("-", "").ToLowerInvariant();
                if (hash != BuildPins.Payload)
                    throw new InvalidDataException("The embedded runtime failed integrity verification.");
            }
            string runtime = Path.Combine(directory, "runtime");
            ZipFile.ExtractToDirectory(zip, runtime);
            var setup = new ProcessStartInfo(Path.Combine(runtime, "python.exe"))
            {
                UseShellExecute = false,
                WorkingDirectory = runtime,
                Arguments = "-B -m indian_ai_lab.connect.native" + (selfTest ? " --self-test" : "")
            };
            using (Process worker = Process.Start(setup))
            {
                worker.WaitForExit();
                return worker.ExitCode;
            }
        }
        catch (Exception error)
        {
            Console.Error.WriteLine("RUDRA Connect could not launch. " + error.GetType().Name);
            if (!selfTest && !Console.IsInputRedirected)
            {
                Console.Error.WriteLine("Press Enter to close.");
                Console.ReadLine();
            }
            return 1;
        }
        finally
        {
            if (Directory.Exists(directory))
            {
                try { Directory.Delete(directory, true); }
                catch (IOException) { }
                catch (UnauthorizedAccessException) { }
            }
        }
    }
}
