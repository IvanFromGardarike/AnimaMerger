using System;
using System.IO;
using System.Diagnostics;
using System.Threading;
using System.Text;
using System.Net;
class AnimaMerger {
    static bool Ready(string url) {
        try {
            var req = (HttpWebRequest)WebRequest.Create(url + "config");
            req.Proxy = null;
            req.Timeout = req.ReadWriteTimeout = 1500;
            req.AllowAutoRedirect = false;
            using (var response = req.GetResponse())
            using (var reader = new StreamReader(response.GetResponseStream())) {
                string json = reader.ReadToEnd();
                return json.Contains("Anima Merger") && json.Contains("\"components\"");
            }
        } catch (WebException) { return false; }
    }

    static int OpenExisting(string url) {
        Console.WriteLine("AnimaMerger уже запущен. Открываю " + url);
        for (int i = 0; i < 60; i++) {
            if (Ready(url)) {
                if (Environment.GetEnvironmentVariable("ANIMA_NO_BROWSER") != "1")
                    Process.Start(new ProcessStartInfo(url) { UseShellExecute = true });
                return 0;
            }
            Thread.Sleep(500);
        }
        throw new Exception("Сервер не ответил. Проверьте первое окно AnimaMerger и адрес " + url);
    }

    static int Main() {
        try { return Run(); }
        catch (Exception ex) {
            Console.Error.WriteLine(ex.Message);
            try { File.AppendAllText(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "launcher-error.log"),
                     DateTime.Now.ToString("s") + " " + ex.Message + Environment.NewLine); }
            catch (Exception) { }
            Console.Error.WriteLine("Нажмите Enter для выхода.");
            Console.ReadLine();
            return 1;
        }
    }

    static int Run() {
        Console.OutputEncoding = Encoding.UTF8;
        Console.Title = "AnimaMerger | Web UI";
        string root = AppDomain.CurrentDomain.BaseDirectory;
        Directory.SetCurrentDirectory(root);
        int port;
        if (!Int32.TryParse(Environment.GetEnvironmentVariable("ANIMA_MERGER_PORT") ?? "7887", out port)
                || port < 1 || port > 65535) throw new Exception("Недопустимый порт.");
        string url = "http://127.0.0.1:" + port + "/";
        using (var guard = new Mutex(false, "Local\\AnimaMergerRevision" + port)) {
            bool locked;
            try { locked = guard.WaitOne(0); } catch (AbandonedMutexException) { locked = true; }
            if (!locked) return OpenExisting(url);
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
                    if (child.ExitCode != 3)
                        throw new Exception("Ошибка запуска AnimaMerger. Код " + child.ExitCode + ".");
                    p.EnvironmentVariables["ANIMA_NO_BROWSER"] = "1";
                }
            }
        }
    }
}
