using System;
using System.IO;
using System.Diagnostics;
using System.Threading;
using System.Text;
using System.Net;
class AnimaMerger {
    static int Main() {
        Console.OutputEncoding = Encoding.UTF8;
        Console.Title = "AnimaMerger | Web UI";
        string root = AppDomain.CurrentDomain.BaseDirectory;
        Directory.SetCurrentDirectory(root);
        using (var guard = new Mutex(false, "Local\\AnimaMergerRevision7887")) {
            bool locked;
            try { locked = guard.WaitOne(0); } catch (AbandonedMutexException) { locked = true; }
            if (!locked) {
                Console.WriteLine("AnimaMerger уже запущен.");
                return 1;
            }
            try {
                string port = Environment.GetEnvironmentVariable("ANIMA_MERGER_PORT") ?? "7887";
                Console.WriteLine("AnimaMerger   |   Web UI   |   CPU");
                Console.WriteLine("После загрузки откройте http://127.0.0.1:" + port + "/");
                Console.WriteLine("Для остановки закройте окно консоли.");
                var p = new ProcessStartInfo(Path.Combine(root,"runtime","python.exe"), "-u app.py");
                p.WorkingDirectory = root;
                p.UseShellExecute = false;
                p.EnvironmentVariables["ANIMA_RUNNER"] = "1";
                p.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
                p.EnvironmentVariables["GRADIO_ANALYTICS_ENABLED"] = "False";
                while (true) {
                    using (var child = Process.Start(p)) {
                        child.WaitForExit();
                        if (child.ExitCode == 0) return 0;
                        if (child.ExitCode != 3) break;
                        p.EnvironmentVariables["ANIMA_NO_BROWSER"] = "1";
                    }
                }
            } catch (Exception ex) { Console.WriteLine(ex.Message); }
            Console.WriteLine("Не удалось запустить приложение. Нажмите Enter для выхода.");
            Console.ReadLine();
            return 1;
        }
    }
}