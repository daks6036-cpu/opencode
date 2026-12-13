package cmd

import (
	"context"
	"fmt"
	"os"
	"os/signal"
	"syscall"

	"github.com/opencode-ai/opencode/internal/app"
	"github.com/opencode-ai/opencode/internal/config"
	"github.com/opencode-ai/opencode/internal/db"
	"github.com/opencode-ai/opencode/internal/server"
	"github.com/spf13/cobra"
)

var serveCmd = &cobra.Command{
	Use:   "serve",
	Short: "Run the OpenCode HTTP API server",
	Long: `Start an HTTP API server that exposes the full OpenCode application:
sessions, chat messages, streaming state, provider API keys, and model
selection — everything the web front-end needs.`,
	RunE: func(cmd *cobra.Command, args []string) error {
		debug, _ := cmd.Flags().GetBool("debug")
		cwd, _ := cmd.Flags().GetString("cwd")
		host, _ := cmd.Flags().GetString("host")
		port, _ := cmd.Flags().GetInt("port")

		if cwd != "" {
			if err := os.Chdir(cwd); err != nil {
				return fmt.Errorf("failed to change directory: %w", err)
			}
		}
		workingDir, err := os.Getwd()
		if err != nil {
			return fmt.Errorf("failed to get working directory: %w", err)
		}

		if _, err := config.Load(workingDir, debug); err != nil {
			return err
		}

		conn, err := db.Connect()
		if err != nil {
			return err
		}

		ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
		defer stop()

		application, err := app.New(ctx, conn)
		if err != nil {
			return err
		}
		defer application.Shutdown()

		initMCPTools(ctx, application)

		srv := server.New(application, host, port)
		fmt.Printf("OpenCode API listening on http://%s:%d\n", host, port)
		return srv.Run(ctx)
	},
}

func init() {
	serveCmd.Flags().BoolP("debug", "d", false, "Enable debug logging")
	serveCmd.Flags().StringP("cwd", "c", "", "Working directory")
	serveCmd.Flags().String("host", "127.0.0.1", "Host to bind the API server on")
	serveCmd.Flags().Int("port", 8081, "Port for the API server")
	rootCmd.AddCommand(serveCmd)
}
